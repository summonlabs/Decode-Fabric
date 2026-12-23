// Regression tests for scheduling, authority, capacity, recovery and
// coordinator defects. Each test can be run alone: regression_test <name>.
#include "test_framework.hpp"
#include "process_utils.hpp"
#include "transactional_helpers.hpp"
#include "decodefabric/binary.hpp"
#include "decodefabric/clock.hpp"
#include "decodefabric/cpu_executor.hpp"
#ifdef DECODEFABRIC_CUDA_ENABLED
#include "decodefabric/cuda_executor.hpp"
#endif
#include "decodefabric/fabric.hpp"
#include "decodefabric/messages.hpp"
#include "decodefabric/protocol.hpp"
#include "decodefabric/transport.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace decodefabric;
using namespace decodefabric::protocol;
using namespace decodefabric::transport;

namespace {

CompatibilityKey key(std::uint64_t adapter = 0) {
  CompatibilityKey k;
  k.model = ModelId::from(1);
  k.revision = ModelRevision::from(1);
  k.adapter = AdapterId::from(adapter);
  k.backend = BackendKind::CPU;
  k.device = DeviceId::from(1);
  k.dtype = DType::F32;
  return k;
}

WorkerDescriptor worker(std::uint64_t id, std::uint64_t boot, const CpuDecodeExecutor& ex,
                        std::uint64_t capacity = 100, std::uint64_t adapter = 0) {
  WorkerDescriptor w;
  w.id = WorkerId::from(id);
  w.boot_id = WorkerBootId::from(boot);
  w.health = WorkerHealth::Healthy;
  w.device = ex.device();
  w.advertised_capacity = capacity;
  w.supported_models.push_back(key(adapter));
  return w;
}

DecodeRequest req(std::uint64_t id, std::uint64_t seq, std::uint64_t budget, std::uint64_t tenant = 1) {
  DecodeRequest r;
  r.id = RequestId::from(id);
  r.initial_attempt = AttemptId::from(id);
  r.tenant = TenantId::from(tenant);
  r.model = ModelId::from(1);
  r.revision = ModelRevision::from(1);
  r.sequence = SequenceId::from(seq);
  r.prompt_length = 4;
  r.max_generation_length = budget;
  r.tenant_weight = 1.0;
  r.latency_class = LatencyClass::Standard;
  r.state.id = StateId::from(seq);
  r.state.estimated_growth = 64;
  return r;
}

std::unique_ptr<DecodeFabric> make_fab(FixedClock& clk, std::uint32_t max_sequences = 8,
                                       std::uint32_t max_attempts = 3) {
  DecodeFabric::Config c;
  c.clock = &clk;
  c.group_limits.max_sequences = max_sequences;
  c.retry_policy.max_attempts = max_attempts;
  return std::make_unique<DecodeFabric>(c);
}

std::vector<Dispatch> cycle(DecodeFabric& fab, FixedClock& clk) {
  clk.advance(1000);
  (void)fab.advance(clk.now());
  return fab.schedule(clk.now());
}

// Schedules and drives dispatches until nothing is active (bounded).
void run_to_idle(DecodeFabric& fab, CpuDecodeExecutor& ex, FixedClock& clk, int max_cycles = 200) {
  for (int i = 0; i < max_cycles && fab.active_sequences() > 0; ++i) {
    for (const Dispatch& d : cycle(fab, clk)) (void)df_test::drive_dispatch(fab, ex, d);
  }
}

DecodeExecutionRequest exec_request(const Dispatch& d) {
  DecodeExecutionRequest q;
  q.dispatch_id = d.id; q.epoch = d.epoch; q.worker = d.worker; q.worker_boot = d.worker_boot;
  q.key = d.key; q.device = d.device; q.reservation_id = d.reservation.value(); q.members = d.members;
  std::string k = d.key.to_string();
  q.group_payload.assign(k.begin(), k.end());
  return q;
}

DecodeExecutionResult outcome_for(const Dispatch& d, MemberOutcomeKind kind) {
  DecodeExecutionResult r;
  r.dispatch_id = d.id; r.epoch = d.epoch; r.worker = d.worker; r.worker_boot = d.worker_boot;
  MemberOutcome mo;
  mo.sequence = d.members[0].sequence;
  mo.kind = kind;
  mo.attempt = d.members[0].attempt;
  mo.generation = d.members[0].generation;
  mo.retryable = kind == MemberOutcomeKind::RetryableFailure;
  r.outcomes.push_back(mo);
  return r;
}

std::uint32_t crc32(const std::uint8_t* p, std::size_t n) {
  std::uint32_t crc = 0xFFFFFFFFu;
  for (std::size_t i = 0; i < n; ++i) {
    crc ^= p[i];
    for (int k = 0; k < 8; ++k) {
      std::uint32_t mask = static_cast<std::uint32_t>(-(static_cast<std::int32_t>(crc & 1)));
      crc = (crc >> 1) ^ (0xEDB88320u & mask);
    }
  }
  return ~crc;
}

// Re-seals a snapshot body with a valid trailing CRC.
std::vector<std::uint8_t> seal(std::vector<std::uint8_t> body) {
  const std::uint32_t c = crc32(body.data(), body.size());
  for (int i = 0; i < 4; ++i) body.push_back(static_cast<std::uint8_t>((c >> (8 * i)) & 0xFF));
  return body;
}

std::vector<std::uint8_t> body_of(const std::vector<std::uint8_t>& snapshot) {
  return std::vector<std::uint8_t>(snapshot.begin(), snapshot.end() - 4);
}

// ---- coordinator process helpers ----------------------------------------

std::vector<std::uint8_t> hello_payload(std::uint64_t id, std::uint64_t boot) {
  binary::Writer wr;
  wr.u64(id); wr.u64(boot); wr.u8(static_cast<std::uint8_t>(WorkerHealth::Healthy));
  wr.u64(256); wr.u64(0); wr.u64(0);
  wr.u64(1);
  wr.u8(static_cast<std::uint8_t>(BackendKind::CPU));
  wr.str("regression fake worker");
  wr.u64(16ull << 30);
  wr.u32(0); wr.u32(0); wr.u32(0xFFFFFFFFu); wr.u32(0);
  wr.u64(1);
  const CompatibilityKey k = key();
  wr.u64(k.model.value()); wr.u64(k.revision.value()); wr.u64(k.adapter.value());
  wr.u8(static_cast<std::uint8_t>(k.backend)); wr.u64(k.device.value());
  wr.u8(static_cast<std::uint8_t>(k.dtype));
  wr.u32(k.tensor_layout); wr.u32(k.kv_representation); wr.u32(k.sequence_requirements); wr.u32(k.operator_policy);
  return wr.take();
}

// A refused loopback connect can take seconds on Windows, so the wait is
// bounded in time rather than in attempts.
bool coordinator_up(int port) {
  const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(8);
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  while (std::chrono::steady_clock::now() < until) {
    TcpConnection c;
    if (c.connect("127.0.0.1", port).ok() && c.send_frame(FrameType::StatusQuery, {}).ok()) {
      auto fr = c.recv_frame();
      if (fr.ok() && fr.value().type == FrameType::StatusReply) return true;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return false;
}

StatusReply status_of(int port) {
  StatusReply s;
  TcpConnection c;
  if (!c.connect("127.0.0.1", port).ok()) return s;
  if (!c.send_frame(FrameType::StatusQuery, {}).ok()) return s;
  auto fr = c.recv_frame();
  if (fr.ok() && fr.value().type == FrameType::StatusReply) {
    auto d = decode_status_reply(fr.value().payload);
    if (d.ok()) return d.value();
  }
  return s;
}

bool submit_to(int port, const DecodeRequest& r) {
  for (int t = 0; t < 300; ++t) {
    TcpConnection c;
    if (c.connect("127.0.0.1", port).ok() &&
        c.send_frame(FrameType::SubmitRequest, encode_submit_request(r)).ok()) {
      auto fr = c.recv_frame();
      if (fr.ok() && fr.value().type == FrameType::SubmitAck) {
        auto a = decode_submit_ack(fr.value().payload);
        if (a.ok() && a.value().admitted) return true;
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return false;
}

std::unique_ptr<TcpConnection> fake_worker(int port, std::uint64_t id, std::uint64_t boot) {
  auto c = std::make_unique<TcpConnection>();
  if (!c->connect("127.0.0.1", port).ok()) return nullptr;
  if (!c->send_frame(FrameType::Hello, hello_payload(id, boot)).ok()) return nullptr;
  (void)c->set_nonblocking(true);
  return c;
}

// Waits (bounded) for the next frame of the given type on a non-blocking connection.
bool next_frame(TcpConnection& c, FrameType type, Frame& out, int tries = 300) {
  for (int i = 0; i < tries; ++i) {
    auto f = c.recv_frame();
    if (f.ok()) {
      if (f.value().type == type) { out = f.value(); return true; }
      continue;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return false;
}

}  // namespace

// ---------------------------------------------------------------------------
// Re-queued work must be dispatchable again
// ---------------------------------------------------------------------------

DF_TEST(reg_u01_worker_loss_requeues_dispatchable) {
  FixedClock clk(1000);
  auto fab = make_fab(clk);
  CpuDecodeExecutor ex(DeviceId::from(1));
  CHECK(fab->register_worker(worker(1, 10, ex)).ok());
  CHECK(fab->register_worker(worker(2, 20, ex)).ok());
  const SequenceId seq = SequenceId::from(101);
  CHECK(fab->submit(req(1, 101, 3)).admitted);
  auto d1 = cycle(*fab, clk);
  CHECK(d1.size() == 1);
  if (d1.size() != 1) return;
  CHECK(fab->mark_worker_dead(d1[0].worker).ok());
  auto d2 = cycle(*fab, clk);
  CHECK(d2.size() == 1);
  CHECK(fab->sequence_state(seq) == SequenceState::Dispatched);
  for (const Dispatch& d : d2) (void)df_test::drive_dispatch(*fab, ex, d);
  run_to_idle(*fab, ex, clk);
  CHECK(fab->sequence_state(seq) == SequenceState::Completed);
  CHECK(fab->sequence_generated(seq) == 3);
  CHECK(fab->active_sequences() == 0);
}

DF_TEST(reg_u02_abort_prepared_requeues_dispatchable) {
  FixedClock clk(1000);
  auto fab = make_fab(clk);
  CpuDecodeExecutor ex(DeviceId::from(1));
  CHECK(fab->register_worker(worker(1, 10, ex)).ok());
  const SequenceId seq = SequenceId::from(102);
  CHECK(fab->submit(req(2, 102, 2)).admitted);
  auto d1 = cycle(*fab, clk);
  CHECK(d1.size() == 1);
  if (d1.size() != 1) return;
  auto prep = ex.prepare(exec_request(d1[0]));
  CHECK(prep.ok());
  if (!prep.ok()) return;
  auto auth = fab->authorize_prepared(prep.value());
  CHECK(auth.ok() && auth.value().members.size() == 1 && auth.value().members[0].has_grant);
  if (!auth.ok() || auth.value().members.empty()) return;
  const PreparedMember& pm = prep.value().members[0];
  AbortPrepared ab;
  ab.proposal = pm.proposal; ab.sequence = pm.sequence; ab.state = pm.state; ab.attempt = pm.attempt;
  ab.generation = pm.generation; ab.dispatch = pm.dispatch; ab.epoch = pm.epoch; ab.worker = pm.worker;
  ab.worker_boot = pm.worker_boot;
  CHECK(fab->abort_prepared(ab).ok());
  (void)ex.abort(ab);
  auto d2 = cycle(*fab, clk);
  CHECK(d2.size() == 1);
  CHECK(fab->sequence_state(seq) == SequenceState::Dispatched);
  for (const Dispatch& d : d2) (void)df_test::drive_dispatch(*fab, ex, d);
  run_to_idle(*fab, ex, clk);
  CHECK(fab->sequence_state(seq) == SequenceState::Completed);
}

DF_TEST(reg_u03_yielded_member_runs_again) {
  FixedClock clk(1000);
  auto fab = make_fab(clk);
  CpuDecodeExecutor ex(DeviceId::from(1));
  CHECK(fab->register_worker(worker(1, 10, ex)).ok());
  const SequenceId seq = SequenceId::from(103);
  CHECK(fab->submit(req(3, 103, 2)).admitted);
  auto d1 = cycle(*fab, clk);
  CHECK(d1.size() == 1);
  if (d1.size() != 1) return;
  CHECK(fab->apply_completion(outcome_for(d1[0], MemberOutcomeKind::Yielded)).ok());
  CHECK(fab->sequence_state(seq) != SequenceState::StepCompleted);
  auto d2 = cycle(*fab, clk);
  CHECK(d2.size() == 1);
  for (const Dispatch& d : d2) (void)df_test::drive_dispatch(*fab, ex, d);
  run_to_idle(*fab, ex, clk);
  CHECK(fab->sequence_state(seq) == SequenceState::Completed);
  CHECK(fab->active_sequences() == 0);
}

DF_TEST(reg_u04_exhausted_retry_is_terminal) {
  FixedClock clk(1000);
  auto fab = make_fab(clk, 8, 1);
  CpuDecodeExecutor ex(DeviceId::from(1));
  CHECK(fab->register_worker(worker(1, 10, ex)).ok());
  const SequenceId seq = SequenceId::from(104);
  CHECK(fab->submit(req(4, 104, 3)).admitted);
  auto d1 = cycle(*fab, clk);
  CHECK(d1.size() == 1);
  if (d1.size() != 1) return;
  CHECK(fab->apply_completion(outcome_for(d1[0], MemberOutcomeKind::RetryableFailure)).ok());
  CHECK(fab->sequence_state(seq) == SequenceState::NonRetryableFailure);
  CHECK(fab->active_sequences() == 0);
}

DF_TEST(reg_u05_nothing_to_generate_refused) {
  FixedClock clk(1000);
  auto fab = make_fab(clk);
  CpuDecodeExecutor ex(DeviceId::from(1));
  CHECK(fab->register_worker(worker(1, 10, ex)).ok());
  DecodeRequest r = req(5, 105, 4);
  r.pregenerated = 4;
  CHECK(!fab->submit(r).admitted);
  (void)cycle(*fab, clk);
  (void)cycle(*fab, clk);
  CHECK(fab->active_sequences() == 0);
  CHECK(fab->stats().sequences_completed == 0);
}

// ---------------------------------------------------------------------------
// Capacity and reservations
// ---------------------------------------------------------------------------

DF_TEST(reg_u06_worker_capacity_returns) {
  FixedClock clk(1000);
  auto fab = make_fab(clk, 1);
  CpuDecodeExecutor ex(DeviceId::from(1));
  CHECK(fab->register_worker(worker(1, 10, ex, 1)).ok());
  for (std::uint64_t i = 0; i < 3; ++i) CHECK(fab->submit(req(60 + i, 160 + i, 2)).admitted);
  run_to_idle(*fab, ex, clk, 100);
  CHECK(fab->active_sequences() == 0);
  CHECK(fab->stats().generated_tokens == 6);
}

DF_TEST(reg_u07_group_reservation_held_by_all_members) {
  FixedClock clk(1000);
  auto fab = make_fab(clk);
  CpuDecodeExecutor ex(DeviceId::from(1));
  CHECK(fab->register_worker(worker(1, 10, ex)).ok());
  CHECK(fab->submit(req(71, 171, 3)).admitted);
  CHECK(fab->submit(req(72, 172, 3)).admitted);
  auto d1 = cycle(*fab, clk);
  CHECK(d1.size() == 1 && d1[0].members.size() == 2);
  if (d1.size() != 1 || d1[0].members.size() != 2) return;
  auto prep = ex.prepare(exec_request(d1[0]));
  CHECK(prep.ok());
  if (!prep.ok()) return;
  auto auth = fab->authorize_prepared(prep.value());
  CHECK(auth.ok());
  if (!auth.ok()) return;
  std::vector<MemberReceipt> receipts;
  for (const auto& ga : auth.value().members) {
    if (!ga.has_grant) continue;
    auto cr = ex.commit(ga.grant);
    if (cr.ok()) receipts.push_back(cr.value());
  }
  CHECK(receipts.size() == 2);
  if (receipts.size() != 2) return;
  ReceiptDecode first;
  first.dispatch_id = d1[0].id; first.epoch = d1[0].epoch; first.worker = d1[0].worker; first.worker_boot = d1[0].worker_boot;
  first.receipts.push_back(receipts[0]);
  CHECK(fab->apply_commit_receipt(first).ok());
  CHECK(fab->snapshot().reservations.size() == 1);   // the other member still runs
  ReceiptDecode second = first;
  second.receipts.clear();
  second.receipts.push_back(receipts[1]);
  CHECK(fab->apply_commit_receipt(second).ok());
  CHECK(fab->snapshot().reservations.empty());
}

DF_TEST(reg_u08_retry_releases_inflight) {
  FixedClock clk(1000);
  auto fab = make_fab(clk);
  CpuDecodeExecutor ex(DeviceId::from(1));
  CHECK(fab->register_worker(worker(1, 10, ex, 1)).ok());
  const SequenceId seq = SequenceId::from(108);
  CHECK(fab->submit(req(8, 108, 2)).admitted);
  auto d1 = cycle(*fab, clk);
  CHECK(d1.size() == 1);
  CHECK(fab->retry(seq).retried);
  CHECK(fab->snapshot().reservations.empty());
  auto d2 = cycle(*fab, clk);
  CHECK(d2.size() == 1);
  for (const Dispatch& d : d2) (void)df_test::drive_dispatch(*fab, ex, d);
  run_to_idle(*fab, ex, clk);
  CHECK(fab->sequence_state(seq) == SequenceState::Completed);
}

// ---------------------------------------------------------------------------
// Authority
// ---------------------------------------------------------------------------

DF_TEST(reg_u09_stale_prepared_replay_keeps_live_dispatch) {
  FixedClock clk(1000);
  auto fab = make_fab(clk);
  CpuDecodeExecutor ex(DeviceId::from(1));
  CHECK(fab->register_worker(worker(1, 10, ex)).ok());
  const SequenceId seq = SequenceId::from(109);
  CHECK(fab->submit(req(9, 109, 3)).admitted);
  auto d1 = cycle(*fab, clk);
  CHECK(d1.size() == 1);
  if (d1.size() != 1) return;
  auto prep1 = ex.prepare(exec_request(d1[0]));
  CHECK(prep1.ok());
  if (!prep1.ok()) return;
  PreparedDecode old = prep1.value();
  auto auth = fab->authorize_prepared(prep1.value());
  CHECK(auth.ok());
  ReceiptDecode rd;
  rd.dispatch_id = d1[0].id; rd.epoch = d1[0].epoch; rd.worker = d1[0].worker; rd.worker_boot = d1[0].worker_boot;
  for (const auto& ga : auth.value().members) if (ga.has_grant) { auto cr = ex.commit(ga.grant); if (cr.ok()) rd.receipts.push_back(cr.value()); }
  CHECK(fab->apply_commit_receipt(rd).ok());
  CHECK(fab->sequence_generated(seq) == 1);
  auto d2 = cycle(*fab, clk);
  CHECK(d2.size() == 1);
  if (d2.size() != 1) return;
  (void)fab->authorize_prepared(old);   // a replay of the finished step
  auto live = fab->in_flight_authority(seq);
  CHECK(live.exists);
  CHECK(live.dispatch == d2[0].id);
  CHECK(fab->snapshot().reservations.size() == 1);
  df_test::DriveResult dr = df_test::drive_dispatch(*fab, ex, d2[0]);
  CHECK(dr.committed == 1);
  CHECK(fab->sequence_generated(seq) == 2);
}

DF_TEST(reg_u10_stale_epoch_completion_keeps_live_dispatch) {
  FixedClock clk(1000);
  auto fab = make_fab(clk);
  CpuDecodeExecutor ex(DeviceId::from(1));
  CHECK(fab->register_worker(worker(1, 10, ex)).ok());
  const SequenceId seq = SequenceId::from(110);
  CHECK(fab->submit(req(10, 110, 3)).admitted);
  auto d1 = cycle(*fab, clk);
  CHECK(d1.size() == 1);
  if (d1.size() != 1) return;
  CHECK(df_test::drive_dispatch(*fab, ex, d1[0]).committed == 1);
  CHECK(fab->roll_epoch().ok());
  auto d2 = cycle(*fab, clk);
  CHECK(d2.size() == 1);
  if (d2.size() != 1) return;
  (void)fab->apply_completion(outcome_for(d1[0], MemberOutcomeKind::Yielded));   // old epoch, old dispatch
  auto live = fab->in_flight_authority(seq);
  CHECK(live.exists);
  CHECK(live.dispatch == d2[0].id);
  CHECK(fab->snapshot().reservations.size() == 1);
  CHECK(df_test::drive_dispatch(*fab, ex, d2[0]).committed == 1);
  CHECK(fab->sequence_generated(seq) == 2);
}

DF_TEST(reg_u11_prepared_from_other_worker_refused) {
  FixedClock clk(1000);
  auto fab = make_fab(clk);
  CpuDecodeExecutor ex(DeviceId::from(1));
  CHECK(fab->register_worker(worker(1, 10, ex)).ok());
  CHECK(fab->register_worker(worker(2, 20, ex)).ok());
  const SequenceId seq = SequenceId::from(111);
  CHECK(fab->submit(req(11, 111, 3)).admitted);
  auto d1 = cycle(*fab, clk);
  CHECK(d1.size() == 1);
  if (d1.size() != 1) return;
  DecodeExecutionRequest q = exec_request(d1[0]);
  const bool to_one = d1[0].worker == WorkerId::from(1);
  q.worker = WorkerId::from(to_one ? 2 : 1);
  q.worker_boot = WorkerBootId::from(to_one ? 20 : 10);
  auto prep = ex.prepare(q);
  CHECK(prep.ok());
  if (!prep.ok()) return;
  auto auth = fab->authorize_prepared(prep.value());
  CHECK(auth.ok());
  if (!auth.ok()) return;
  std::size_t grants = 0;
  for (const auto& ga : auth.value().members) if (ga.has_grant) ++grants;
  CHECK(grants == 0);
  CHECK(!fab->has_pending_grant(seq));
}

DF_TEST(reg_u12_completion_from_other_worker_refused) {
  FixedClock clk(1000);
  auto fab = make_fab(clk);
  CpuDecodeExecutor ex(DeviceId::from(1));
  CHECK(fab->register_worker(worker(1, 10, ex)).ok());
  CHECK(fab->register_worker(worker(2, 20, ex)).ok());
  const SequenceId seq = SequenceId::from(112);
  CHECK(fab->submit(req(12, 112, 3)).admitted);
  auto d1 = cycle(*fab, clk);
  CHECK(d1.size() == 1);
  if (d1.size() != 1) return;
  DecodeExecutionResult r = outcome_for(d1[0], MemberOutcomeKind::NonRetryableFailure);
  const bool to_one = d1[0].worker == WorkerId::from(1);
  r.worker = WorkerId::from(to_one ? 2 : 1);
  r.worker_boot = WorkerBootId::from(to_one ? 20 : 10);
  (void)fab->apply_completion(r);
  CHECK(fab->sequence_state(seq) == SequenceState::Dispatched);
  CHECK(fab->active_sequences() == 1);
}

DF_TEST(reg_u13_completion_for_undispatched_refused) {
  FixedClock clk(1000);
  auto fab = make_fab(clk);
  CpuDecodeExecutor ex(DeviceId::from(1));
  CHECK(fab->register_worker(worker(1, 10, ex)).ok());
  const SequenceId seq = SequenceId::from(113);
  CHECK(fab->submit(req(13, 113, 3)).admitted);
  DecodeExecutionResult r;
  r.epoch = fab->epoch();
  r.worker = WorkerId::from(77);
  MemberOutcome mo;
  mo.sequence = seq;
  mo.kind = MemberOutcomeKind::Cancelled;
  mo.attempt = AttemptId::from(13);
  mo.generation = DecodeGeneration::from(0);
  r.outcomes.push_back(mo);
  (void)fab->apply_completion(r);   // nothing was ever dispatched for it
  CHECK(fab->sequence_state(seq) == SequenceState::Ready);
  CHECK(fab->active_sequences() == 1);
  CHECK(fab->stats().sequences_cancelled == 0);
}

DF_TEST(reg_u14_restarted_worker_requeues) {
  FixedClock clk(1000);
  auto fab = make_fab(clk);
  CpuDecodeExecutor ex(DeviceId::from(1));
  CHECK(fab->register_worker(worker(1, 10, ex)).ok());
  const SequenceId seq = SequenceId::from(114);
  CHECK(fab->submit(req(14, 114, 2)).admitted);
  auto d1 = cycle(*fab, clk);
  CHECK(d1.size() == 1);
  CHECK(fab->register_worker(worker(1, 11, ex)).ok());   // the worker process restarted
  auto d2 = cycle(*fab, clk);
  CHECK(d2.size() == 1);
  if (d2.size() != 1) return;
  CHECK(d2[0].worker_boot == WorkerBootId::from(11));
  (void)df_test::drive_dispatch(*fab, ex, d2[0]);
  run_to_idle(*fab, ex, clk);
  CHECK(fab->sequence_state(seq) == SequenceState::Completed);
}

DF_TEST(reg_u15_duplicate_prepared_keeps_grant) {
  FixedClock clk(1000);
  auto fab = make_fab(clk);
  CpuDecodeExecutor ex(DeviceId::from(1));
  CHECK(fab->register_worker(worker(1, 10, ex)).ok());
  const SequenceId seq = SequenceId::from(115);
  CHECK(fab->submit(req(15, 115, 3)).admitted);
  auto d1 = cycle(*fab, clk);
  CHECK(d1.size() == 1);
  if (d1.size() != 1) return;
  auto prep = ex.prepare(exec_request(d1[0]));
  CHECK(prep.ok());
  if (!prep.ok()) return;
  auto auth = fab->authorize_prepared(prep.value());
  CHECK(auth.ok());
  if (!auth.ok()) return;
  (void)fab->authorize_prepared(prep.value());   // the same prepared result again
  ReceiptDecode rd;
  rd.dispatch_id = d1[0].id; rd.epoch = d1[0].epoch; rd.worker = d1[0].worker; rd.worker_boot = d1[0].worker_boot;
  for (const auto& ga : auth.value().members) if (ga.has_grant) { auto cr = ex.commit(ga.grant); if (cr.ok()) rd.receipts.push_back(cr.value()); }
  CHECK(rd.receipts.size() == 1);
  CHECK(fab->apply_commit_receipt(rd).ok());
  CHECK(fab->sequence_generated(seq) == 1);
  CHECK(ex.committed_tokens(StateId::from(115)) == 1);
}

// ---------------------------------------------------------------------------
// Recovery
// ---------------------------------------------------------------------------

DF_TEST(reg_u16_recovery_requeues_inflight) {
  FixedClock clk(1000);
  auto fab = make_fab(clk);
  CpuDecodeExecutor ex(DeviceId::from(1));
  CHECK(fab->register_worker(worker(1, 10, ex)).ok());
  const SequenceId seq = SequenceId::from(116);
  CHECK(fab->submit(req(16, 116, 2)).admitted);
  CHECK(cycle(*fab, clk).size() == 1);
  auto bytes = fab->serialize_state();
  CHECK(bytes.ok());
  if (!bytes.ok()) return;
  FixedClock clk2(5000);
  auto fab2 = make_fab(clk2);
  CHECK(fab2->recover_state(bytes.value()).ok());
  CHECK(fab2->register_worker(worker(1, 12, ex)).ok());
  auto d = cycle(*fab2, clk2);
  CHECK(d.size() == 1);
  for (const Dispatch& x : d) (void)df_test::drive_dispatch(*fab2, ex, x);
  CpuDecodeExecutor fresh(DeviceId::from(1));
  run_to_idle(*fab2, fresh, clk2);
  CHECK(fab2->sequence_state(seq) == SequenceState::Completed);
}

DF_TEST(reg_u17_recovery_refuses_bad_state_and_keeps_live) {
  FixedClock clk(1000);
  auto src = make_fab(clk);
  CpuDecodeExecutor ex(DeviceId::from(1));
  CHECK(src->register_worker(worker(1, 10, ex)).ok());
  CHECK(src->submit(req(17, 117, 3)).admitted);
  auto good = src->serialize_state();
  CHECK(good.ok());
  if (!good.ok()) return;

  FixedClock clk2(1000);
  auto live = make_fab(clk2);
  CHECK(live->register_worker(worker(1, 10, ex)).ok());
  CHECK(live->submit(req(18, 118, 3)).admitted);

  std::vector<std::uint8_t> trailing = body_of(good.value());
  for (int i = 0; i < 4; ++i) trailing.push_back(0);
  CHECK(live->recover_state(seal(trailing)).is_error());

  std::vector<std::uint8_t> bad_state = body_of(good.value());
  CHECK(bad_state.size() > 157);
  if (bad_state.size() <= 157) return;
  bad_state[157] = 77;   // the first sequence record's state byte
  CHECK(live->recover_state(seal(bad_state)).is_error());

  // The backend of the committed steps ends the sequence record; four counts follow it.
  std::vector<std::uint8_t> bad_backend = body_of(good.value());
  const std::size_t backend_at = bad_backend.size() - 33;
  CHECK(bad_backend[backend_at] == 0);
  bad_backend[backend_at] = 1;
  CHECK(make_fab(clk2)->recover_state(seal(bad_backend)).ok());
  bad_backend[backend_at] = 77;
  CHECK(live->recover_state(seal(bad_backend)).is_error());

  std::vector<std::uint8_t> truncated = body_of(good.value());
  truncated.resize(truncated.size() - 10);
  CHECK(live->recover_state(seal(truncated)).is_error());

  // The refused snapshots left the live fabric as it was.
  CHECK(live->active_sequences() == 1);
  CHECK(live->sequence_state(SequenceId::from(118)) == SequenceState::Ready);
  CHECK(live->sequence_state(SequenceId::from(117)) == SequenceState::Admitted);   // unknown here

  // An empty version-3 snapshot is still read.
  binary::Writer w;
  w.u8('D'); w.u8('F'); w.u8('S'); w.u8('T'); w.u32(3);
  w.u64(4); w.u64(1); w.u64(1); w.u64(0); w.u64(0); w.u64(0); w.u64(0);
  CHECK(live->recover_state(seal(w.take())).ok());
  CHECK(live->epoch() == CoordinatorEpoch::from(4));
}

DF_TEST(reg_u18_recovery_counts_only_live_tenant_work) {
  FixedClock clk(1000);
  DecodeFabric::Config c;
  c.clock = &clk;
  c.group_limits.max_tenant_share = 1;
  DecodeFabric fab(c);
  CpuDecodeExecutor ex(DeviceId::from(1));
  CHECK(fab.register_worker(worker(1, 10, ex)).ok());
  CHECK(fab.submit(req(19, 119, 1, 5)).admitted);
  run_to_idle(fab, ex, clk);
  CHECK(fab.sequence_state(SequenceId::from(119)) == SequenceState::Completed);
  auto bytes = fab.serialize_state();
  CHECK(bytes.ok());
  if (!bytes.ok()) return;
  FixedClock clk2(1000);
  DecodeFabric::Config c2 = c;
  c2.clock = &clk2;
  DecodeFabric fab2(c2);
  CHECK(fab2.recover_state(bytes.value()).ok());
  CHECK(fab2.register_worker(worker(1, 10, ex)).ok());
  CHECK(fab2.submit(req(20, 120, 1, 5)).admitted);   // the finished sequence holds no share
}

DF_TEST(reg_u19_recovery_keeps_request_identity) {
  FixedClock clk(1000);
  auto fab = make_fab(clk);
  CpuDecodeExecutor ex(DeviceId::from(1));
  CHECK(fab->register_worker(worker(1, 10, ex, 100, 7)).ok());
  DecodeRequest r = req(21, 121, 3);
  r.adapter = AdapterId::from(7);
  r.device_constraint = DeviceId::from(1);
  r.sampling_metadata = std::string("\x01\x02", 2);
  CHECK(fab->submit(r).admitted);
  auto bytes = fab->serialize_state();
  CHECK(bytes.ok());
  if (!bytes.ok()) return;
  FixedClock clk2(1000);
  auto fab2 = make_fab(clk2);
  CHECK(fab2->recover_state(bytes.value()).ok());
  CHECK(fab2->register_worker(worker(1, 10, ex, 100, 7)).ok());
  auto d = cycle(*fab2, clk2);
  CHECK(d.size() == 1);
  if (d.size() != 1 || d[0].members.empty()) return;
  CHECK(d[0].key.adapter == AdapterId::from(7));
  CHECK(d[0].members[0].payload == std::vector<std::uint8_t>({0x01, 0x02}));
}

DF_TEST(reg_u20_recovery_never_reuses_grant_ids) {
  FixedClock clk(1000);
  auto fab = make_fab(clk);
  CpuDecodeExecutor ex(DeviceId::from(1));
  CHECK(fab->register_worker(worker(1, 10, ex)).ok());
  const SequenceId seq = SequenceId::from(122);
  CHECK(fab->submit(req(22, 122, 3)).admitted);
  auto d1 = cycle(*fab, clk);
  CHECK(d1.size() == 1);
  if (d1.size() != 1) return;
  CHECK(df_test::drive_dispatch(*fab, ex, d1[0]).committed == 1);
  auto bytes = fab->serialize_state();
  CHECK(bytes.ok());
  if (!bytes.ok()) return;
  FixedClock clk2(1000);
  auto fab2 = make_fab(clk2);
  CHECK(fab2->recover_state(bytes.value()).ok());
  CHECK(fab2->register_worker(worker(1, 10, ex)).ok());
  auto d2 = cycle(*fab2, clk2);
  CHECK(d2.size() == 1);
  if (d2.size() != 1) return;
  auto prep = ex.prepare(exec_request(d2[0]));
  CHECK(prep.ok());
  if (!prep.ok()) return;
  auto auth = fab2->authorize_prepared(prep.value());
  CHECK(auth.ok());
  if (!auth.ok()) return;
  std::size_t grants = 0;
  for (const auto& ga : auth.value().members) {
    if (!ga.has_grant) continue;
    ++grants;
    CHECK(ga.grant.grant_id.value() > 1);
    CHECK(fab2->grant_status(ga.grant.grant_id) == 0);
  }
  CHECK(grants == 1);
  CHECK(fab2->has_pending_grant(seq));
}

DF_TEST(reg_u21_recovery_returns_live_reservations) {
  FixedClock clk(1000);
  auto fab = make_fab(clk);
  CpuDecodeExecutor ex(DeviceId::from(1));
  CHECK(fab->register_worker(worker(1, 10, ex, 1)).ok());
  CHECK(fab->submit(req(23, 123, 3)).admitted);
  CHECK(cycle(*fab, clk).size() == 1);
  CHECK(fab->snapshot().reservations.size() == 1);
  FixedClock clk0(1000);
  auto empty = make_fab(clk0);
  auto bytes = empty->serialize_state();
  CHECK(bytes.ok());
  if (!bytes.ok()) return;
  CHECK(fab->recover_state(bytes.value()).ok());
  CHECK(fab->snapshot().reservations.empty());
  CHECK(fab->submit(req(24, 124, 1)).admitted);
  CHECK(cycle(*fab, clk).size() == 1);   // the worker's only unit is free again
}

DF_TEST(reg_u22_zero_event_capacity) {
  FixedClock clk(1000);
  DecodeFabric::Config c;
  c.clock = &clk;
  c.event_capacity = 0;
  DecodeFabric fab(c);
  CpuDecodeExecutor ex(DeviceId::from(1));
  CHECK(fab.register_worker(worker(1, 10, ex)).ok());
  CHECK(fab.submit(req(25, 125, 2)).admitted);
  run_to_idle(fab, ex, clk);
  CHECK(fab.active_sequences() == 0);
  CHECK(fab.events().empty());
}

#ifdef DECODEFABRIC_CUDA_ENABLED
// A CUDA worker that adopts a sequence (another worker ran it, or it
// restarted) rebuilds the committed state from the committed-token count. The
// rebuilt state must be the one the device steps produced, or no later step
// can be authorized against the recorded committed-state digest.
DF_TEST(reg_u23_cuda_rebuilt_state_matches_device_steps) {
  DecodeMemberSpec m;
  m.sequence = SequenceId::from(201);
  m.attempt = AttemptId::from(1);
  m.state.id = StateId::from(201);
  m.remaining_budget = 16;
  CudaDecodeExecutor stepped(DeviceId::from(1), 0);
  for (std::uint64_t step = 0; step < 3; ++step) {
    DecodeExecutionRequest q;
    q.dispatch_id = DispatchId::from(step + 1); q.epoch = CoordinatorEpoch::from(1);
    q.worker = WorkerId::from(1); q.worker_boot = WorkerBootId::from(1);
    m.generated_tokens = step;
    m.generation = DecodeGeneration::from(step + 1);
    q.members = {m};
    auto prep = stepped.prepare(q);
    CHECK(prep.ok());
    if (!prep.ok() || prep.value().members.empty()) return;
    const PreparedMember& pm = prep.value().members[0];
    CommitGrant g;
    g.grant_id = GrantId::from(step + 1); g.proposal = pm.proposal; g.epoch = q.epoch;
    g.worker = q.worker; g.worker_boot = q.worker_boot; g.sequence = pm.sequence; g.state = pm.state;
    g.attempt = pm.attempt; g.generation = pm.generation; g.dispatch = q.dispatch_id;
    g.committed_position = pm.committed_position_before;
    g.pre_state_digest = pm.pre_state_digest; g.post_state_digest = pm.post_state_digest;
    CHECK(stepped.commit(g).ok());
  }
  CudaDecodeExecutor adopting(DeviceId::from(1), 0);
  DecodeExecutionRequest q;
  q.dispatch_id = DispatchId::from(10); q.epoch = CoordinatorEpoch::from(1);
  q.worker = WorkerId::from(2); q.worker_boot = WorkerBootId::from(2);
  m.generated_tokens = 3;
  m.generation = DecodeGeneration::from(4);
  q.members = {m};
  auto prep = adopting.prepare(q);
  CHECK(prep.ok());
  if (!prep.ok() || prep.value().members.empty()) return;
  CHECK(prep.value().members[0].pre_state_digest == stepped.committed_state_digest(StateId::from(201)));
}
#endif

// ---------------------------------------------------------------------------
// Coordinator process
// ---------------------------------------------------------------------------

DF_TEST(reg_c01_replaced_connection_keeps_restarted_worker) {
  const int port = 48311;
  SpawnedProcess coord = spawn_process(tools_dir() + "/df-coordinator.exe", std::to_string(port), ".");
  CHECK(coord.ok);
  if (!coord.ok) return;
  CHECK(coordinator_up(port));
  auto old_conn = fake_worker(port, 1, 100);
  CHECK(old_conn != nullptr);
  std::this_thread::sleep_for(std::chrono::milliseconds(150));
  auto new_conn = fake_worker(port, 1, 200);   // the worker restarted
  CHECK(new_conn != nullptr);
  std::this_thread::sleep_for(std::chrono::milliseconds(150));
  old_conn.reset();   // the previous process's connection ends afterwards
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  CHECK(submit_to(port, req(31, 131, 2)));
  Frame f;
  CHECK(new_conn != nullptr && next_frame(*new_conn, FrameType::ExecuteRequest, f));
  coord.kill();
}

DF_TEST(reg_c02_prepared_for_another_worker_ignored) {
  const int port = 48312;
  SpawnedProcess coord = spawn_process(tools_dir() + "/df-coordinator.exe", std::to_string(port), ".");
  CHECK(coord.ok);
  if (!coord.ok) return;
  CHECK(coordinator_up(port));
  auto a = fake_worker(port, 1, 100);
  auto b = fake_worker(port, 2, 200);
  CHECK(a != nullptr && b != nullptr);
  if (!a || !b) { coord.kill(); return; }
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  CHECK(submit_to(port, req(32, 132, 2)));
  TcpConnection* got = nullptr;
  TcpConnection* other = nullptr;
  Frame f;
  for (int i = 0; i < 300 && !got; ++i) {
    if (next_frame(*a, FrameType::ExecuteRequest, f, 1)) { got = a.get(); other = b.get(); }
    else if (next_frame(*b, FrameType::ExecuteRequest, f, 1)) { got = b.get(); other = a.get(); }
    else std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  CHECK(got != nullptr);
  if (!got) { coord.kill(); return; }
  auto dreq = decode_execute_request(f.payload);
  CHECK(dreq.ok());
  if (!dreq.ok() || dreq.value().members.empty()) { coord.kill(); return; }
  const DecodeExecutionRequest& q = dreq.value();
  PreparedDecode pd;
  pd.dispatch_id = q.dispatch_id; pd.epoch = q.epoch; pd.worker = q.worker; pd.worker_boot = q.worker_boot;
  PreparedMember pm;
  pm.sequence = q.members[0].sequence; pm.state = q.members[0].state.id; pm.attempt = q.members[0].attempt;
  pm.generation = q.members[0].generation; pm.dispatch = q.dispatch_id; pm.epoch = q.epoch;
  pm.worker = q.worker; pm.worker_boot = q.worker_boot; pm.proposal = ProposalId::from(9001);
  pm.pre_state_digest = 1; pm.post_state_digest = 2; pm.delta_digest = 3;
  pm.committed_position_before = 0; pm.committed_position_after = 1;
  pm.outcome.sequence = pm.sequence; pm.outcome.kind = MemberOutcomeKind::StepSuccessContinue;
  pm.outcome.attempt = pm.attempt; pm.outcome.generation = pm.generation; pm.outcome.generated = 1;
  pd.members.push_back(pm);
  // The worker that was not dispatched to claims the other worker's step.
  CHECK(other->send_frame(FrameType::PreparedResult, encode_prepared_result(pd)).ok());
  Frame g;
  CHECK(!next_frame(*other, FrameType::CommitGrant, g, 100));
  coord.kill();
}

DF_TEST(reg_c03_coordinator_expires_deadlines) {
  const int port = 48313;
  SpawnedProcess coord = spawn_process(tools_dir() + "/df-coordinator.exe", std::to_string(port), ".");
  CHECK(coord.ok);
  if (!coord.ok) return;
  CHECK(coordinator_up(port));
  auto w = fake_worker(port, 1, 100);   // never answers
  CHECK(w != nullptr);
  std::this_thread::sleep_for(std::chrono::milliseconds(150));
  DecodeRequest r = req(33, 133, 4);
  r.deadline = TimePoint(1);   // long past on the coordinator's monotonic clock
  CHECK(submit_to(port, r));
  bool expired = false;
  for (int i = 0; i < 300 && !expired; ++i) {
    StatusReply s = status_of(port);
    if (s.requests_admitted == 1 && s.active == 0) expired = true;
    else std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  CHECK(expired);
  coord.kill();
}

DF_TEST(reg_c04_loop_count_serves_then_exits) {
  const int port = 48314;
  SpawnedProcess coord = spawn_process(tools_dir() + "/df-coordinator.exe", std::to_string(port) + " 600", ".");
  CHECK(coord.ok);
  if (!coord.ok) return;
  CHECK(coordinator_up(port));
  const DWORD rc = WaitForSingleObject(coord.h, 30000);
  CHECK(rc == WAIT_OBJECT_0);
  coord.kill();
}

// ---------------------------------------------------------------------------
// Work must always reach an outcome
// ---------------------------------------------------------------------------

namespace decodefabric {
Result<void> run_coordinator(DecodeFabric& fab, int listen_port, int max_loops, std::atomic<bool>& running);
}

namespace {

// Runs pump cycles until nothing is active (bounded).
void pump_to_idle(DecodeFabric& fab, DecodeExecutor& ex, FixedClock& clk, int max_cycles = 60) {
  for (int i = 0; i < max_cycles && fab.active_sequences() > 0; ++i) {
    clk.advance(1000);
    (void)fab.pump_once(ex, clk.now());
  }
}

// A CPU executor whose failures the test chooses.
struct FaultyExecutor final : DecodeExecutor {
  CpuDecodeExecutor cpu{DeviceId::from(1)};
  int fail_commits = 0, throw_prepares = 0, drop_members = 0;
  bool wrong_digest = false;
  ExecutorId id() const override { return cpu.id(); }
  BackendKind backend() const override { return cpu.backend(); }
  DeviceDescriptor device() const override { return cpu.device(); }
  bool supports(const CompatibilityKey& k) const override { return cpu.supports(k); }
  Result<PreparedDecode> prepare(const DecodeExecutionRequest& q) override {
    if (throw_prepares > 0) { --throw_prepares; throw std::runtime_error("device lost"); }
    auto p = cpu.prepare(q);
    if (p.ok() && drop_members > 0 && !p.value().members.empty()) { --drop_members; p.value().members.pop_back(); }
    if (p.ok() && wrong_digest && q.members[0].generated_tokens > 0)
      for (PreparedMember& m : p.value().members) ++m.pre_state_digest;
    return p;
  }
  Result<MemberReceipt> commit(const CommitGrant& g) override {
    if (fail_commits > 0) { --fail_commits; return failed<MemberReceipt>(ErrorCode::BackendError, "commit failed"); }
    return cpu.commit(g);
  }
  Result<void> abort(const AbortPrepared& a) override { return cpu.abort(a); }
};

template <class Ex>
void refused_receipt_then_retry(Ex& ex, const WorkerDescriptor& w) {
  FixedClock clk(1000);
  auto fab = make_fab(clk);
  CHECK(fab->register_worker(w).ok());
  const SequenceId seq = SequenceId::from(301);
  CHECK(fab->submit(req(301, 301, 4)).admitted);
  auto d = cycle(*fab, clk);
  CHECK(d.size() == 1);
  if (d.size() != 1) return;
  auto prep = ex.prepare(exec_request(d[0]));
  CHECK(prep.ok());
  if (!prep.ok()) return;
  auto auth = fab->authorize_prepared(prep.value());
  CHECK(auth.ok() && auth.value().members.size() == 1 && auth.value().members[0].has_grant);
  if (!auth.ok() || auth.value().members.empty()) return;
  CHECK(ex.commit(auth.value().members[0].grant).ok());   // the executor is one step ahead
  CHECK(fab->retry(seq).retried);                         // and its receipt is void
  pump_to_idle(*fab, ex, clk);
  CHECK(fab->sequence_generated(seq) == 4);
  CHECK(fab->sequence_state(seq) == SequenceState::Completed);
}

template <class Ex>
void retry_then_another_worker(Ex& first, Ex& second, const WorkerDescriptor& w) {
  FixedClock clk(1000);
  auto fab = make_fab(clk);
  CHECK(fab->register_worker(w).ok());
  const SequenceId seq = SequenceId::from(302);
  CHECK(fab->submit(req(302, 302, 5)).admitted);
  for (int i = 0; i < 2; ++i) { clk.advance(1000); (void)fab->pump_once(first, clk.now()); }
  auto d = cycle(*fab, clk);
  CHECK(d.size() == 1);
  if (d.size() != 1) return;
  CHECK(fab->apply_completion(outcome_for(d[0], MemberOutcomeKind::RetryableFailure)).ok());
  pump_to_idle(*fab, second, clk);
  CHECK(fab->sequence_generated(seq) == 5);
}

template <class Config>
void keep_finished(Config& c, std::uint32_t n) {
  if constexpr (requires { c.limits.max_finished_sequences; }) c.limits.max_finished_sequences = n;
}

std::string cli_command(const std::string& args) {
  return "\"\"" + tools_dir() + "\\..\\cli\\decodefabric-cli.exe\" " + args + " > nul 2>&1\"";
}

}  // namespace

DF_TEST(reg_w01_refused_receipt_is_rebuilt) {
  CpuDecodeExecutor ex(DeviceId::from(1));
  refused_receipt_then_retry(ex, worker(1, 10, ex));
}

DF_TEST(reg_w02_retry_can_move_to_another_worker) {
  CpuDecodeExecutor a(DeviceId::from(1)), b(DeviceId::from(1));
  retry_then_another_worker(a, b, worker(1, 10, a));
}

DF_TEST(reg_w03_a_failing_member_fails_alone) {
  FixedClock clk(1000);
  auto fab = make_fab(clk);
  CpuDecodeExecutor ex(DeviceId::from(1));
  CHECK(fab->register_worker(worker(1, 10, ex)).ok());
  CHECK(fab->submit(req(303, 303, 3)).admitted);
  CHECK(fab->submit(req(304, 304, 3)).admitted);
  auto d = cycle(*fab, clk);
  CHECK(d.size() == 1 && d[0].members.size() == 2);
  if (d.size() != 1 || d[0].members.size() != 2) return;
  DecodeExecutionRequest one = exec_request(d[0]);
  one.members.pop_back();
  CHECK(ex.prepare(one).ok());
  auto both = ex.prepare(exec_request(d[0]));   // the first member is already prepared
  CHECK(both.ok());
  if (!both.ok()) return;
  std::size_t good = 0;
  for (const PreparedMember& m : both.value().members) if (m.is_commit_eligible()) ++good;
  CHECK(both.value().members.size() == 2 && good == 1);
}

DF_TEST(reg_w04_work_goes_to_a_worker_with_its_adapter) {
  FixedClock clk(1000);
  auto fab = make_fab(clk);
  CpuDecodeExecutor ex(DeviceId::from(1));
  CHECK(fab->register_worker(worker(1, 10, ex, 100, 5)).ok());
  CHECK(fab->register_worker(worker(2, 20, ex, 100, 6)).ok());
  for (std::uint64_t a = 5; a <= 6; ++a) {
    DecodeRequest r = req(300 + a, 300 + a, 2);
    r.adapter = AdapterId::from(a);
    CHECK(fab->submit(r).admitted);
  }
  auto d = cycle(*fab, clk);
  CHECK(d.size() == 2);
  for (const Dispatch& x : d) CHECK(x.worker.value() + 4 == x.key.adapter.value());
}

DF_TEST(reg_w05_a_lost_worker_takes_no_new_work) {
  for (std::uint64_t lost = 1; lost <= 2; ++lost) {
    FixedClock clk(1000);
    auto fab = make_fab(clk);
    for (std::uint64_t id = 1; id <= 2; ++id) {
      CpuDecodeExecutor ex(DeviceId::from(id));
      WorkerDescriptor w = worker(id, id, ex);
      w.supported_models[0].device = DeviceId::from(id);
      CHECK(fab->register_worker(w).ok());
    }
    CHECK(fab->mark_worker_dead(WorkerId::from(lost)).ok());
    CHECK(fab->submit(req(307, 307, 2)).admitted);
    auto d = cycle(*fab, clk);
    CHECK(d.size() == 1 && d[0].worker.value() == 3 - lost);
  }
}

DF_TEST(reg_w06_a_group_shrinks_to_the_free_memory) {
  FixedClock clk(1000);
  auto fab = make_fab(clk);
  CpuDecodeExecutor ex(DeviceId::from(1));
  WorkerDescriptor w = worker(1, 10, ex);
  w.device.memory_bytes = 200;   // three members at 64 bytes each
  CHECK(fab->register_worker(w).ok());
  for (std::uint64_t i = 0; i < 8; ++i) CHECK(fab->submit(req(310 + i, 310 + i, 2)).admitted);
  auto d = cycle(*fab, clk);
  CHECK(d.size() == 1 && d[0].members.size() == 3);
  for (const Dispatch& x : d) (void)df_test::drive_dispatch(*fab, ex, x);
  run_to_idle(*fab, ex, clk);
  CHECK(fab->active_sequences() == 0);
}

DF_TEST(reg_w07_an_executor_failure_is_retried) {
  for (int mode = 0; mode < 3; ++mode) {
    FixedClock clk(1000);
    auto fab = make_fab(clk);
    FaultyExecutor ex;
    (mode == 0 ? ex.fail_commits : mode == 1 ? ex.throw_prepares : ex.drop_members) = 1;
    CHECK(fab->register_worker(worker(1, 10, ex.cpu)).ok());
    CHECK(fab->submit(req(320, 320, 3)).admitted);
    pump_to_idle(*fab, ex, clk);
    CHECK(fab->sequence_generated(SequenceId::from(320)) == 3);
  }
}

DF_TEST(reg_w08_a_state_that_never_matches_ends) {
  FixedClock clk(1000);
  auto fab = make_fab(clk);
  FaultyExecutor ex;
  ex.wrong_digest = true;
  CHECK(fab->register_worker(worker(1, 10, ex.cpu)).ok());
  CHECK(fab->submit(req(321, 321, 5)).admitted);
  pump_to_idle(*fab, ex, clk);
  CHECK(fab->sequence_state(SequenceId::from(321)) == SequenceState::NonRetryableFailure);
}

DF_TEST(reg_w09_work_a_worker_refused_runs_again) {
  FixedClock clk(1000);
  auto fab = make_fab(clk);
  CpuDecodeExecutor ex(DeviceId::from(1));
  CHECK(fab->register_worker(worker(1, 10, ex)).ok());
  CHECK(fab->submit(req(322, 322, 2)).admitted);
  auto d = cycle(*fab, clk);
  CHECK(d.size() == 1);
  if (d.size() != 1) return;
  CHECK(fab->apply_completion(outcome_for(d[0], MemberOutcomeKind::StaleAuthorityRejected)).ok());
  CHECK(cycle(*fab, clk).size() == 1);
}

DF_TEST(reg_w10_a_failure_after_an_epoch_roll_ends_its_grant) {
  FixedClock clk(1000);
  auto fab = make_fab(clk);
  CpuDecodeExecutor ex(DeviceId::from(1));
  CHECK(fab->register_worker(worker(1, 10, ex)).ok());
  CHECK(fab->submit(req(323, 323, 2)).admitted);
  auto d = cycle(*fab, clk);
  CHECK(d.size() == 1);
  if (d.size() != 1) return;
  auto prep = ex.prepare(exec_request(d[0]));
  CHECK(prep.ok() && fab->authorize_prepared(prep.value()).ok());
  CHECK(fab->has_pending_grant(SequenceId::from(323)));
  CHECK(fab->roll_epoch().ok());
  CHECK(fab->apply_completion(outcome_for(d[0], MemberOutcomeKind::RetryableFailure)).ok());
  CHECK(!fab->has_pending_grant(SequenceId::from(323)));
  CHECK(cycle(*fab, clk).size() == 1);
}

// ---------------------------------------------------------------------------
// Limits, admission and what a coordinator keeps
// ---------------------------------------------------------------------------

DF_TEST(reg_w11_settled_grants_are_forgotten) {
  FixedClock clk(1000);
  auto fab = make_fab(clk, 256);
  CpuDecodeExecutor ex(DeviceId::from(1));
  CHECK(fab->register_worker(worker(1, 10, ex, 1000)).ok());
  for (std::uint64_t i = 1; i <= 256; ++i) CHECK(fab->submit(req(i, i, 520)).admitted);
  run_to_idle(*fab, ex, clk, 600);
  CHECK(fab->active_sequences() == 0);
  CHECK(fab->receipt_count() == 256 * 520);
  CHECK(fab->grant_status(GrantId::from(1)) == -1);
}

DF_TEST(reg_w12_finished_sequences_are_forgotten) {
  FixedClock clk(1000);
  DecodeFabric::Config c;
  c.clock = &clk;
  keep_finished(c, 10);
  DecodeFabric fab(c);
  CpuDecodeExecutor ex(DeviceId::from(1));
  CHECK(fab.register_worker(worker(1, 10, ex)).ok());
  for (std::uint64_t i = 1; i <= 50; ++i) {
    CHECK(fab.submit(req(i, i, 1)).admitted);
    run_to_idle(fab, ex, clk);
  }
  CHECK(fab.snapshot().completed <= 11);
}

DF_TEST(reg_w13_ids_handed_out_after_a_snapshot_stay_unused) {
  FixedClock clk(1000);
  auto fab = make_fab(clk);
  CpuDecodeExecutor ex(DeviceId::from(1));
  CHECK(fab->register_worker(worker(1, 10, ex)).ok());
  CHECK(fab->submit(req(330, 330, 3)).admitted);
  auto bytes = fab->serialize_state();
  auto before = cycle(*fab, clk);
  CHECK(bytes.ok() && before.size() == 1);
  if (!bytes.ok() || before.size() != 1) return;
  auto after_crash = make_fab(clk);
  CHECK(after_crash->recover_state(bytes.value()).ok());
  CHECK(after_crash->register_worker(worker(1, 10, ex)).ok());
  auto after = cycle(*after_crash, clk);
  CHECK(after.size() == 1 && after[0].id != before[0].id);
}

DF_TEST(reg_w14_deadlines_survive_a_machine_restart) {
  constexpr Nanoseconds second = 1000000000;
  FixedClock clk(100000 * second);
  auto fab = make_fab(clk);
  DecodeRequest r = req(331, 331, 3);
  CpuDecodeExecutor ex(DeviceId::from(1));
  CHECK(fab->register_worker(worker(1, 10, ex)).ok());
  r.deadline = clk.now() + 10 * second;
  CHECK(fab->submit(r).admitted);
  auto bytes = fab->serialize_state();
  CHECK(bytes.ok());
  if (!bytes.ok()) return;
  FixedClock restarted(5 * second);
  auto fab2 = make_fab(restarted);
  CHECK(fab2->recover_state(bytes.value()).ok());
  restarted.advance(9 * second);
  CHECK(fab2->advance(restarted.now()).ok());
  CHECK(fab2->active_sequences() == 1);
  restarted.advance(2 * second);
  CHECK(fab2->advance(restarted.now()).ok());
  CHECK(fab2->sequence_state(r.sequence) == SequenceState::DeadlineExpired);
}

DF_TEST(reg_w15_service_follows_the_tenant_weights) {
  FixedClock clk(1000);
  auto fab = make_fab(clk, 1);
  CpuDecodeExecutor ex(DeviceId::from(1));
  CHECK(fab->register_worker(worker(1, 10, ex)).ok());
  DecodeRequest heavy = req(341, 341, 1000, 2);
  heavy.tenant_weight = 3.0;
  CHECK(fab->submit(req(340, 340, 1000, 1)).admitted);
  CHECK(fab->submit(heavy).admitted);
  for (int i = 0; i < 80; ++i) for (const Dispatch& d : cycle(*fab, clk)) (void)df_test::drive_dispatch(*fab, ex, d);
  const std::uint64_t light = fab->sequence_generated(SequenceId::from(340));
  const std::uint64_t weighted = fab->sequence_generated(SequenceId::from(341));
  CHECK(light + weighted == 80);
  CHECK(light >= 15 && weighted >= 2 * light);
}

DF_TEST(reg_w16_the_configured_limits_hold) {
  CpuDecodeExecutor ex(DeviceId::from(1));
  const auto members = [&](void (*set)(DecodeFabric::Config&)) {
    FixedClock clk(1000);
    DecodeFabric::Config c;
    c.clock = &clk;
    c.group_limits.max_sequences = 8;
    set(c);
    DecodeFabric fab(c);
    CHECK(fab.register_worker(worker(1, 10, ex)).ok());
    for (std::uint64_t i = 1; i <= 8; ++i) (void)fab.submit(req(i, i, 5));
    std::size_t n = 0;
    for (const Dispatch& d : cycle(fab, clk)) n += d.members.size();
    return n;
  };
  CHECK(members([](DecodeFabric::Config&) {}) == 8);
  CHECK(members([](DecodeFabric::Config& c) { c.limits.max_outstanding_tokens = 12; }) == 2);
  CHECK(members([](DecodeFabric::Config& c) { c.limits.tokens_per_cycle_budget = 3; }) == 3);
  CHECK(members([](DecodeFabric::Config& c) { c.limits.max_ready_candidates = 4; }) == 4);
  CHECK(members([](DecodeFabric::Config& c) { c.group_limits.max_work_units = 9; }) == 2);
  CHECK(members([](DecodeFabric::Config& c) { c.group_limits.max_kv_growth_bytes = 330; }) == 5);
}

DF_TEST(reg_w17_requests_that_cannot_be_served_are_refused) {
  FixedClock clk(1000);
  DecodeFabric::Config c;
  c.clock = &clk;
  c.group_limits.max_latency_class = LatencyClass::Interactive;
  DecodeFabric fab(c);
  CpuDecodeExecutor ex(DeviceId::from(1));
  CHECK(fab.register_worker(worker(1, 10, ex)).ok());
  CHECK(!fab.submit(req(350, 350, 2)).admitted);   // a Standard request, above the limit
  DecodeRequest r = req(351, 351, 2);
  r.latency_class = LatencyClass::Interactive;
  CHECK(fab.submit(r).admitted);
  DecodeRequest same_id = req(351, 352, 2);
  same_id.latency_class = LatencyClass::Interactive;
  CHECK(!fab.submit(same_id).admitted);
  DecodeRequest same_state = req(353, 353, 2);
  same_state.latency_class = LatencyClass::Interactive;
  same_state.state.id = r.state.id;
  CHECK(!fab.submit(same_state).admitted);
  DecodeRequest odd = req(354, 354, 2);
  odd.latency_class = static_cast<LatencyClass>(99);
  CHECK(!odd.validate().ok());
  CHECK(!decode_submit_request(encode_submit_request(odd)).ok());
}

DF_TEST(reg_w18_sequences_without_a_state_id_get_their_own) {
  FixedClock clk(1000);
  auto fab = make_fab(clk);
  CpuDecodeExecutor ex(DeviceId::from(1));
  CHECK(fab->register_worker(worker(1, 10, ex)).ok());
  for (std::uint64_t i = 1; i <= 3; ++i) {
    DecodeRequest r = req(360 + i, 360 + i, 2 + i);
    r.state.id = StateId::null();
    CHECK(fab->submit(r).admitted);
  }
  CHECK(fab->active_sequences() == 3);
  run_to_idle(*fab, ex, clk);
  CHECK(fab->snapshot().completed == 3);
}

DF_TEST(reg_w19_events_and_counters_describe_the_run) {
  FixedClock clk(1000);
  DecodeFabric::Config c;
  c.clock = &clk;
  c.event_capacity = 16;
  c.group_limits.max_sequences = 8;
  DecodeFabric fab(c);
  CpuDecodeExecutor ex(DeviceId::from(1));
  CHECK(fab.register_worker(worker(1, 10, ex)).ok());
  for (std::uint64_t i = 1; i <= 4; ++i) CHECK(fab.submit(req(370 + i, 370 + i, i)).admitted);
  auto d = cycle(fab, clk);
  CHECK(fab.snapshot().groups.size() == 1);
  for (const Dispatch& x : d) (void)df_test::drive_dispatch(fab, ex, x);
  run_to_idle(fab, ex, clk);
  const auto ev = fab.events();
  CHECK(ev.size() == 16);
  bool ordered = true;
  for (std::size_t i = 1; i < ev.size(); ++i) ordered = ordered && ev[i - 1].id.value() < ev[i].id.value();
  CHECK(ordered);
  const Stats s = fab.stats();
  CHECK(s.group_formed == 1);
  CHECK(s.group_shrank == 3);
  CHECK(s.total_queue_ns > 0);
}

DF_TEST(reg_w20_explain_names_the_reason) {
  FixedClock clk(1000);
  auto fab = make_fab(clk);
  CpuDecodeExecutor ex(DeviceId::from(1));
  CHECK(fab->register_worker(worker(1, 10, ex, 1)).ok());
  CHECK(fab->submit(req(380, 380, 2)).admitted);
  CHECK(cycle(*fab, clk).size() == 1);
  CHECK(fab->submit(req(381, 381, 2)).admitted);
  const Explain busy = fab->explain(SequenceId::from(381), "why_waiting");
  CHECK(busy.factors == std::vector<std::string>{"worker_capacity_in_use"});
  CHECK(fab->mark_worker_dead(WorkerId::from(1)).ok());
  const Explain lost = fab->explain(SequenceId::from(381), "why_waiting");
  CHECK(lost.factors == std::vector<std::string>{"no_compatible_worker"});
  const std::string json = fab->explain(SequenceId::from(381), "a\"b\\c\n").to_json();
  CHECK(json.find("a\\\"b\\\\c\\u000a") != std::string::npos);
}

DF_TEST(reg_w21_outcomes_out_of_range_are_refused) {
  DecodeExecutionResult r;
  r.outcomes.emplace_back();
  r.outcomes[0].kind = static_cast<MemberOutcomeKind>(77);
  CHECK(!decode_execute_result(encode_execute_result(r)).ok());
  PreparedDecode p;
  p.members.emplace_back();
  p.members[0].outcome.kind = static_cast<MemberOutcomeKind>(77);
  CHECK(!decode_prepared_result(encode_prepared_result(p)).ok());
  CommitGrant g;
  g.outcome_kind = static_cast<MemberOutcomeKind>(77);
  CHECK(!decode_commit_grant(encode_commit_grant(g)).ok());
}

DF_TEST(reg_w22_an_oversized_message_is_not_sent) {
  TcpConnection c;
  auto r = c.send_frame(FrameType::SubmitRequest, std::vector<std::uint8_t>(kDefaultMaxFrameBytes));
  CHECK(!r.ok() && r.error().code == ErrorCode::ProtocolOversizedFrame);
}

// ---------------------------------------------------------------------------
// Records on disk
// ---------------------------------------------------------------------------

DF_TEST(reg_w23_scopes_have_their_own_records) {
  FilePersistence fp("df_reg_w23");
  CHECK(fp.write("a_b", {1}).ok());
  CHECK(fp.write("a/b", {2}).ok());
  auto one = fp.read("a_b"); auto two = fp.read("a/b");
  CHECK(one.ok() && one.value() == std::vector<std::uint8_t>{1});
  CHECK(two.ok() && two.value() == std::vector<std::uint8_t>{2});
  std::filesystem::remove_all("df_reg_w23");
}

DF_TEST(reg_w24_a_reader_does_not_fail_a_write) {
  FilePersistence fp("df_reg_w24");
  CHECK(fp.write("state", {1}).ok());
  HANDLE h = CreateFileA("df_reg_w24\\state.rec", GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
  CHECK(h != INVALID_HANDLE_VALUE);
  std::thread reader([h] { std::this_thread::sleep_for(std::chrono::milliseconds(150)); CloseHandle(h); });
  CHECK(fp.write("state", {2}).ok());
  reader.join();
  auto r = fp.read("state");
  CHECK(r.ok() && r.value() == std::vector<std::uint8_t>{2});
  std::filesystem::remove_all("df_reg_w24");
}

DF_TEST(reg_w25_writers_do_not_share_a_file) {
  FilePersistence fp("df_reg_w25");
  std::atomic<int> failures{0};
  std::vector<std::thread> writers;
  for (int k = 0; k < 4; ++k)
    writers.emplace_back([&, k] {
      for (int i = 0; i < 25; ++i)
        if (!fp.write("state", std::vector<std::uint8_t>(20000, static_cast<std::uint8_t>(k))).ok()) ++failures;
    });
  for (auto& t : writers) t.join();
  CHECK(failures == 0);
  auto r = fp.read("state");
  CHECK(r.ok() && r.value().size() == 20000 && std::count(r.value().begin(), r.value().end(), r.value()[0]) == 20000);
  std::filesystem::remove_all("df_reg_w25");
}

// ---------------------------------------------------------------------------
// Coordinator and worker over the network
// ---------------------------------------------------------------------------

DF_TEST(reg_x01_a_worker_that_leaves_returns_its_work) {
  const int port = 48321;
  SpawnedProcess coord = spawn_process(tools_dir() + "/df-coordinator.exe", std::to_string(port), ".");
  CHECK(coord.ok && coordinator_up(port));
  auto a = fake_worker(port, 1, 100);
  CHECK(a != nullptr && submit_to(port, req(401, 401, 2)));
  Frame f;
  CHECK(a && next_frame(*a, FrameType::ExecuteRequest, f));
  if (a) (void)a->send_frame(FrameType::Shutdown, {});
  auto b = fake_worker(port, 2, 200);
  CHECK(b && next_frame(*b, FrameType::ExecuteRequest, f));
  coord.kill();
}

DF_TEST(reg_x02_a_failed_prepare_is_dispatched_again) {
  const int port = 48322;
  SpawnedProcess coord = spawn_process(tools_dir() + "/df-coordinator.exe", std::to_string(port), ".");
  CHECK(coord.ok && coordinator_up(port));
  auto a = fake_worker(port, 1, 100);
  CHECK(a != nullptr && submit_to(port, req(402, 402, 2)));
  Frame f;
  CHECK(a && next_frame(*a, FrameType::ExecuteRequest, f));
  auto q = decode_execute_request(f.payload);
  CHECK(q.ok());
  if (a && q.ok()) {
    PreparedDecode p;
    p.dispatch_id = q.value().dispatch_id; p.epoch = q.value().epoch;
    p.worker = q.value().worker; p.worker_boot = q.value().worker_boot;
    p.group_error = ErrorCode::BackendError; p.group_error_message = "out of memory";
    CHECK(a->send_frame(FrameType::PreparedResult, encode_prepared_result(p)).ok());
    CHECK(next_frame(*a, FrameType::ExecuteRequest, f));
  }
  coord.kill();
}

DF_TEST(reg_x03_a_worker_that_reconnects_gets_its_work_again) {
  const int port = 48323;
  SpawnedProcess coord = spawn_process(tools_dir() + "/df-coordinator.exe", std::to_string(port), ".");
  CHECK(coord.ok && coordinator_up(port));
  auto a = fake_worker(port, 1, 100);
  CHECK(a != nullptr && submit_to(port, req(403, 403, 2)));
  Frame f;
  CHECK(a && next_frame(*a, FrameType::ExecuteRequest, f));
  auto again = fake_worker(port, 1, 100);
  CHECK(again && next_frame(*again, FrameType::ExecuteRequest, f));
  coord.kill();
}

DF_TEST(reg_x04_every_client_message_is_answered) {
  const int port = 48324;
  SpawnedProcess coord = spawn_process(tools_dir() + "/df-coordinator.exe", std::to_string(port), ".");
  CHECK(coord.ok && coordinator_up(port));
  TcpConnection c;
  CHECK(c.connect("127.0.0.1", port).ok());
  (void)c.set_nonblocking(true);
  Frame f;
  CHECK(c.send_frame(FrameType::SubmitRequest, {1, 2, 3}).ok());
  CHECK(next_frame(c, FrameType::Error, f));
  CHECK(c.send_frame(FrameType::GrantStatus, {}).ok());
  CHECK(next_frame(c, FrameType::Error, f));
  coord.kill();
}

DF_TEST(reg_x05_a_port_has_one_coordinator) {
  const int port = 48325;
  SpawnedProcess coord = spawn_process(tools_dir() + "/df-coordinator.exe", std::to_string(port), ".");
  CHECK(coord.ok && coordinator_up(port));
  SpawnedProcess second = spawn_process(tools_dir() + "/df-coordinator.exe", std::to_string(port), ".");
  CHECK(second.ok && WaitForSingleObject(second.h, 5000) == WAIT_OBJECT_0);
  second.kill();
  coord.kill();
}

DF_TEST(reg_x06_nothing_serves_after_the_coordinator_returns) {
  const int port = 48326;
  DecodeFabric fab{DecodeFabric::Config{}};
  std::atomic<bool> running{true};
  std::thread t([&] { (void)run_coordinator(fab, port, -1, running); });
  CHECK(coordinator_up(port));
  TcpConnection c;
  CHECK(c.connect("127.0.0.1", port).ok());
  (void)c.set_nonblocking(true);
  Frame f;
  CHECK(c.send_frame(FrameType::StatusQuery, {}).ok());
  CHECK(next_frame(c, FrameType::StatusReply, f));
  running = false;
  t.join();
  (void)c.send_frame(FrameType::StatusQuery, {});
  CHECK(!next_frame(c, FrameType::StatusReply, f, 50));
}

DF_TEST(reg_x07_a_worker_reports_a_failed_commit) {
  const int port = 48327;
  TcpListener listener;
  CHECK(listener.listen("127.0.0.1", port).ok());
  SpawnedProcess w = spawn_process(tools_dir() + "/df-worker.exe", "127.0.0.1 " + std::to_string(port) + " 1 100 1", ".");
  CHECK(w.ok);
  if (!w.ok) return;
  auto c = listener.accept();
  CHECK(c.ok());
  if (!c.ok()) { w.kill(); return; }
  TcpConnection conn = std::move(c.value());
  (void)conn.set_nonblocking(true);
  Frame f;
  CHECK(next_frame(conn, FrameType::Hello, f));
  CommitGrant g;
  g.grant_id = GrantId::from(1); g.worker = WorkerId::from(1); g.worker_boot = WorkerBootId::from(100);
  g.sequence = SequenceId::from(5); g.state = StateId::from(5); g.dispatch = DispatchId::from(9);
  CHECK(conn.send_frame(FrameType::CommitGrant, encode_commit_grant(g)).ok());
  CHECK(next_frame(conn, FrameType::ExecuteResult, f));
  auto r = decode_execute_result(f.payload);
  CHECK(r.ok() && r.value().dispatch_id == g.dispatch && r.value().outcomes.size() == 1 &&
        r.value().outcomes[0].kind == MemberOutcomeKind::RetryableFailure);
  w.kill();
}

DF_TEST(reg_x08_the_command_line_reports_failures) {
  const int port = 48328;
  SpawnedProcess coord = spawn_process(tools_dir() + "/df-coordinator.exe", std::to_string(port), ".");
  CHECK(coord.ok && coordinator_up(port));
  const std::string at = " 127.0.0.1 " + std::to_string(port);
  CHECK(std::system(cli_command("status" + at).c_str()) == 0);
  CHECK(std::system(cli_command("cancel" + at + " 77").c_str()) != 0);   // no such request
  CHECK(std::system(cli_command("inspect" + at + " 7x").c_str()) != 0);
  coord.kill();
  FilePersistence fp("df_reg_x08");
  CHECK(fp.write("state", {1, 2, 3}).ok());
  CHECK(std::system(cli_command("recover df_reg_x08").c_str()) == 0);
  auto r = fp.read("state");
  CHECK(r.ok() && r.value() == std::vector<std::uint8_t>({1, 2, 3}));
  std::filesystem::remove_all("df_reg_x08");
}

#ifdef DECODEFABRIC_CUDA_ENABLED
DF_TEST(reg_y01_cuda_state_is_rebuilt_after_a_retry) {
  CudaDecodeExecutor a(DeviceId::from(1), 0), b(DeviceId::from(1), 0), c(DeviceId::from(1), 0);
  CpuDecodeExecutor cpu(DeviceId::from(1));
  WorkerDescriptor w = worker(1, 10, cpu);
  w.device = a.device();
  w.supported_models[0].backend = BackendKind::CUDA;
  refused_receipt_then_retry(a, w);
  retry_then_another_worker(b, c, w);   // executors belong to one fabric
}

DF_TEST(reg_y02_a_sequence_stays_on_its_backend) {
  FixedClock clk(1000);
  auto fab = make_fab(clk);
  CudaDecodeExecutor cuda(DeviceId::from(1), 0);
  CpuDecodeExecutor cpu(DeviceId::from(1));
  WorkerDescriptor w = worker(2, 10, cpu);
  w.device = cuda.device();
  w.supported_models[0].backend = BackendKind::CUDA;
  CHECK(fab->register_worker(w).ok());
  CHECK(fab->submit(req(420, 420, 4)).admitted);
  clk.advance(1000);
  (void)fab->pump_once(cuda, clk.now());
  CHECK(fab->sequence_generated(SequenceId::from(420)) == 1);
  CHECK(fab->register_worker(worker(1, 10, cpu)).ok());   // a CPU worker, first by id
  auto d = cycle(*fab, clk);
  CHECK(d.size() == 1 && d[0].key.backend == BackendKind::CUDA);
}
#endif
