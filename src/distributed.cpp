#include "decodefabric/fabric.hpp"
#include "decodefabric/cpu_executor.hpp"
#include "decodefabric/cuda_executor.hpp"
#include "decodefabric/binary.hpp"
#include "decodefabric/messages.hpp"
#include "decodefabric/protocol.hpp"
#include "decodefabric/transport.hpp"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifdef _MSC_VER
#pragma comment(lib, "ws2_32.lib")
#endif

namespace decodefabric {

using namespace decodefabric::protocol;
using namespace decodefabric::transport;
using decodefabric::binary::Reader;
using decodefabric::binary::Writer;

namespace {

// ---------------------------------------------------------------------------
// Worker descriptor (de)serialization over the wire.
// ---------------------------------------------------------------------------
std::vector<std::uint8_t> enc_worker(const WorkerDescriptor& w) {
  Writer wr;
  wr.u64(w.id.value()); wr.u64(w.boot_id.value());
  wr.u8(static_cast<std::uint8_t>(w.health));
  wr.u64(w.advertised_capacity); wr.u64(w.active_reservations); wr.u64(w.generation);
  wr.u64(w.device.id.value());
  wr.u8(static_cast<std::uint8_t>(w.device.backend));
  wr.str(w.device.name);
  wr.u64(w.device.memory_bytes);
  wr.u32(w.device.compute_capability_major); wr.u32(w.device.compute_capability_minor);
  wr.u32(w.device.supported_dtypes); wr.u32(w.device.max_groups_concurrent);
  wr.u64(static_cast<std::uint64_t>(w.supported_models.size()));
  for (const CompatibilityKey& k : w.supported_models) {
    wr.u64(k.model.value()); wr.u64(k.revision.value()); wr.u64(k.adapter.value());
    wr.u8(static_cast<std::uint8_t>(k.backend));
    wr.u64(k.device.value());
    wr.u8(static_cast<std::uint8_t>(k.dtype));
    wr.u32(k.tensor_layout); wr.u32(k.kv_representation);
    wr.u32(k.sequence_requirements); wr.u32(k.operator_policy);
  }
  return wr.take();
}

Result<WorkerDescriptor> dec_worker(const std::vector<std::uint8_t>& bytes) {
  Reader rd(bytes);
  WorkerDescriptor w;
  auto a = rd.u64(); if (!a.ok()) return Result<WorkerDescriptor>{a.error()};
  auto b = rd.u64(); if (!b.ok()) return Result<WorkerDescriptor>{b.error()};
  auto c = rd.u8(); if (!c.ok()) return Result<WorkerDescriptor>{c.error()};
  auto d = rd.u64(); if (!d.ok()) return Result<WorkerDescriptor>{d.error()};
  auto e = rd.u64(); if (!e.ok()) return Result<WorkerDescriptor>{e.error()};
  auto f = rd.u64(); if (!f.ok()) return Result<WorkerDescriptor>{f.error()};
  auto g = rd.u64(); if (!g.ok()) return Result<WorkerDescriptor>{g.error()};
  auto h = rd.u8(); if (!h.ok()) return Result<WorkerDescriptor>{h.error()};
  auto i = rd.str(); if (!i.ok()) return Result<WorkerDescriptor>{i.error()};
  auto j = rd.u64(); if (!j.ok()) return Result<WorkerDescriptor>{j.error()};
  auto m1 = rd.u32(); if (!m1.ok()) return Result<WorkerDescriptor>{m1.error()};
  auto m2 = rd.u32(); if (!m2.ok()) return Result<WorkerDescriptor>{m2.error()};
  auto m3 = rd.u32(); if (!m3.ok()) return Result<WorkerDescriptor>{m3.error()};
  auto m4 = rd.u32(); if (!m4.ok()) return Result<WorkerDescriptor>{m4.error()};
  auto n = rd.u64(); if (!n.ok()) return Result<WorkerDescriptor>{n.error()};
  const auto known_backend = [](std::uint8_t v) { return v <= static_cast<std::uint8_t>(BackendKind::CUDA); };
  if (c.value() > static_cast<std::uint8_t>(WorkerHealth::Failed) || !known_backend(h.value()))
    return Result<WorkerDescriptor>{Error{ErrorCode::ProtocolInvalidField, "worker field out of range"}};
  if (n.value() > 4096) return Result<WorkerDescriptor>{Error{ErrorCode::ProtocolInvalidField, "too many models"}};
  for (std::uint64_t k = 0; k < n.value(); ++k) {
    CompatibilityKey key;
    auto ka = rd.u64(); if (!ka.ok()) return Result<WorkerDescriptor>{ka.error()};
    auto kb = rd.u64(); if (!kb.ok()) return Result<WorkerDescriptor>{kb.error()};
    auto kc = rd.u64(); if (!kc.ok()) return Result<WorkerDescriptor>{kc.error()};
    auto kd = rd.u8(); if (!kd.ok()) return Result<WorkerDescriptor>{kd.error()};
    auto ke = rd.u64(); if (!ke.ok()) return Result<WorkerDescriptor>{ke.error()};
    auto kf = rd.u8(); if (!kf.ok()) return Result<WorkerDescriptor>{kf.error()};
    auto kg = rd.u32(); if (!kg.ok()) return Result<WorkerDescriptor>{kg.error()};
    auto kh = rd.u32(); if (!kh.ok()) return Result<WorkerDescriptor>{kh.error()};
    auto ki = rd.u32(); if (!ki.ok()) return Result<WorkerDescriptor>{ki.error()};
    auto kj = rd.u32(); if (!kj.ok()) return Result<WorkerDescriptor>{kj.error()};
    if (!known_backend(kd.value())) return Result<WorkerDescriptor>{Error{ErrorCode::ProtocolInvalidField, "backend out of range"}};
    key.model = ModelId::from(ka.value()); key.revision = ModelRevision::from(kb.value());
    key.adapter = AdapterId::from(kc.value()); key.backend = static_cast<BackendKind>(kd.value());
    key.device = DeviceId::from(ke.value()); key.dtype = static_cast<DType>(kf.value());
    key.tensor_layout = kg.value(); key.kv_representation = kh.value();
    key.sequence_requirements = ki.value(); key.operator_policy = kj.value();
    w.supported_models.push_back(key);
  }
  w.id = WorkerId::from(a.value()); w.boot_id = WorkerBootId::from(b.value());
  w.health = static_cast<WorkerHealth>(c.value());
  w.advertised_capacity = d.value(); w.active_reservations = e.value(); w.generation = f.value();
  w.device.id = DeviceId::from(g.value()); w.device.backend = static_cast<BackendKind>(h.value());
  w.device.name = i.value(); w.device.memory_bytes = j.value();
  w.device.compute_capability_major = m1.value(); w.device.compute_capability_minor = m2.value();
  w.device.supported_dtypes = m3.value(); w.device.max_groups_concurrent = m4.value();
  return Result<WorkerDescriptor>::ok(w);
}

CompatibilityKey make_supported_key(DeviceId device, BackendKind backend) {
  CompatibilityKey k;
  k.model = ModelId::from(1);
  k.revision = ModelRevision::from(1);
  k.backend = backend;
  k.device = device;
  k.dtype = DType::F32;
  return k;
}

void reply_error(TcpConnection& conn, const std::string& what) {
  Writer w; w.str(what);
  (void)conn.send_frame(FrameType::Error, w.take());
}

// What the threads of one run_coordinator call share.
struct Coordinator {
  struct Session {
    std::shared_ptr<TcpConnection> conn;
    std::thread thread;
    std::atomic<bool> done{false};
  };

  DecodeFabric& fab;
  std::atomic<bool>& running;
  std::mutex mu;
  std::map<WorkerId, std::shared_ptr<TcpConnection>> workers;  // guarded by mu
  std::list<Session> sessions;  // the accept thread, then run_coordinator

  // Ends a worker whose connection is gone, and queues its work again. Only
  // the connection that currently stands for the worker reports it dead: one
  // that a restarted worker has replaced must not mark the new process dead.
  // The lock is held across the check and the marking so that a registration
  // cannot slip in between.
  void drop_worker(WorkerId id, const std::shared_ptr<TcpConnection>& conn) {
    std::lock_guard<std::mutex> lk(mu);
    auto it = workers.find(id);
    if ((it == workers.end() ? nullptr : it->second) != conn) return;
    (void)fab.mark_worker_dead(id);
    if (it != workers.end()) workers.erase(it);
    if (conn) conn->interrupt();
  }

  // A dispatch that did not reach its worker.
  void not_sent(const Dispatch& d, MemberOutcomeKind kind, const Error& why) {
    DecodeExecutionResult r;
    r.dispatch_id = d.id; r.epoch = d.epoch; r.worker = d.worker; r.worker_boot = d.worker_boot;
    for (const DecodeMemberSpec& m : d.members) {
      MemberOutcome mo;
      mo.sequence = m.sequence; mo.attempt = m.attempt; mo.generation = m.generation;
      mo.kind = kind; mo.error_code = why.code; mo.error_message = why.message;
      r.outcomes.push_back(std::move(mo));
    }
    (void)fab.apply_completion(r);
  }

  void dispatch(const Dispatch& d);
  void serve(const std::shared_ptr<TcpConnection>& sp);
};

void Coordinator::dispatch(const Dispatch& d) {
  std::shared_ptr<TcpConnection> conn;
  {
    std::lock_guard<std::mutex> lk(mu);
    auto it = workers.find(d.worker);
    if (it != workers.end()) conn = it->second;
  }
  Result<void> sent = failed<void>(ErrorCode::WorkerUnavailable, "the worker is not connected");
  if (conn) {
    DecodeExecutionRequest req;
    req.dispatch_id = d.id; req.epoch = d.epoch; req.worker = d.worker; req.worker_boot = d.worker_boot;
    req.key = d.key; req.device = d.device; req.reservation_id = d.reservation.value(); req.members = d.members;
    { std::string k = d.key.to_string(); req.group_payload.assign(k.begin(), k.end()); }
    sent = conn->send_frame(FrameType::ExecuteRequest, encode_execute_request(req));
  }
  if (sent.ok()) return;
  if (sent.error().code == ErrorCode::ProtocolOversizedFrame) {
    // The worker is fine; the group would never fit.
    not_sent(d, MemberOutcomeKind::RetryableFailure, sent.error());
    return;
  }
  not_sent(d, MemberOutcomeKind::StaleAuthorityRejected, sent.error());
  drop_worker(d.worker, conn);
}

void Coordinator::serve(const std::shared_ptr<TcpConnection>& sp) {
  Coordinator& co = *this;
    // First frame should be a Hello (worker) or a client request.
    auto first = sp->recv_frame();
    if (!first.ok()) return;
    Frame fr = first.value();
    if (fr.type == FrameType::Hello) {
      auto wd = dec_worker(fr.payload);
      if (!wd.ok()) { reply_error(*sp, wd.error().message); return; }
      WorkerDescriptor w = wd.value();
      {
        // The connection is published before the worker becomes eligible for
        // dispatch, so no dispatch is issued to a worker the scheduler cannot
        // reach. Work sent over an earlier connection of the same worker gets
        // no answer any more and is queued again.
        std::lock_guard<std::mutex> lk(co.mu);
        auto it = co.workers.find(w.id);
        if (it != co.workers.end()) {
          it->second->interrupt();
          (void)fab.mark_worker_dead(w.id);
        }
        co.workers[w.id] = sp;
        if (!fab.register_worker(w).ok()) {
          co.workers.erase(w.id);
          reply_error(*sp, "worker refused");
          return;
        }
      }
      // Worker I/O loop: read PreparedResult / CommitReceipt, detect death.
      while (running) {
        auto next = sp->recv_frame();
        if (!next.ok()) {
          co.drop_worker(w.id, sp);
          break;
        }
        Frame f = next.value();
        if (f.type == FrameType::PreparedResult) {
          auto res = decode_prepared_result(f.payload);
          // A worker answers only for itself: a result naming another worker
          // or boot would have that worker's commit grant sent to this one.
          if (res.ok() && res.value().worker == w.id && res.value().worker_boot == w.boot_id) {
            auto auth = fab.authorize_prepared(res.value());
            if (auth.ok()) {
              // Send a one-use commit grant (or an abort) back to the worker
              // over the same worker connection.
              for (const auto& ga : auth.value().members) {
                if (ga.has_grant) (void)sp->send_frame(FrameType::CommitGrant, encode_commit_grant(ga.grant));
                else if (ga.has_abort) (void)sp->send_frame(FrameType::AbortPrepared, encode_abort_prepared(ga.abort_spec));
              }
            }
          }
        } else if (f.type == FrameType::CommitReceipt) {
          auto rc = decode_commit_receipts(f.payload);
          if (rc.ok() && rc.value().worker == w.id && rc.value().worker_boot == w.boot_id)
            (void)fab.apply_commit_receipt(rc.value());
        } else if (f.type == FrameType::ExecuteResult) {
          // Members the worker could not commit.
          auto er = decode_execute_result(f.payload);
          if (er.ok() && er.value().worker == w.id && er.value().worker_boot == w.boot_id)
            (void)fab.apply_completion(er.value());
        } else if (f.type == FrameType::Shutdown) {
          co.drop_worker(w.id, sp);
          break;
        }
      }
    } else {
      // Client-style connection (submission, cancellation, status, snapshot,
      // and stale ExecuteResults for the closure proof).
      Frame f = fr;  // process the frame we already read
      while (running) {
        switch (f.type) {
          case FrameType::SubmitRequest: {
            auto req = decode_submit_request(f.payload);
            if (!req.ok()) { reply_error(*sp, req.error().message); break; }
            AdmissionDecision d = fab.submit(req.value());
            SubmitAck a; a.admitted = d.admitted; a.sequence = d.sequence; a.reason = d.reason;
            (void)sp->send_frame(FrameType::SubmitAck, encode_submit_ack(a));
            break;
          }
          case FrameType::CancelRequest: {
            auto q = decode_query(f.payload);
            if (!q.ok()) reply_error(*sp, q.error().message);
            if (q.ok()) { CancelResult r = fab.cancel_request(q.value().request); (void)sp->send_frame(FrameType::Acknowledge, std::vector<std::uint8_t>{static_cast<std::uint8_t>(r.cancelled ? 1 : 0)}); }
            break;
          }
          case FrameType::StatusQuery: {
            Snapshot sn = fab.snapshot();
            StatusReply s; s.active = static_cast<std::uint32_t>(sn.active); s.ready = static_cast<std::uint32_t>(sn.ready);
            s.generated_tokens = sn.stats.generated_tokens; s.decode_steps = sn.stats.decode_steps;
            s.groups = static_cast<std::uint32_t>(sn.groups.size()); s.requests_admitted = sn.stats.requests_admitted;
            s.stale_rejections = fab.stale_rejections(); s.epoch = fab.epoch().value();
            (void)sp->send_frame(FrameType::StatusReply, encode_status_reply(s));
            break;
          }
          case FrameType::SnapshotRequest: {
            Snapshot sn = fab.snapshot();
            (void)sp->send_frame(FrameType::SnapshotReply, encode_snapshot_reply(sn.to_json()));
            break;
          }
          case FrameType::GetAuthority: {
            auto q = decode_get_authority(f.payload);
            AuthorityReply a;
            if (q.ok()) {
              a.sequence = q.value().sequence;
              auto ia = fab.in_flight_authority(q.value().sequence);
              if (ia.exists) {
                a.exists = true; a.dispatch = ia.dispatch; a.epoch = ia.epoch;
                a.worker = ia.worker; a.worker_boot = ia.worker_boot;
                a.attempt = ia.attempt; a.generation = ia.generation; a.generated = ia.generated;
              }
            }
            (void)sp->send_frame(FrameType::AuthorityReply, encode_authority_reply(a));
            break;
          }
          case FrameType::ExecuteResult: {
            // Stale replay path (closure proof / adversarial tests).
            auto res = decode_execute_result(f.payload);
            if (res.ok()) {
              (void)fab.apply_completion(res.value());
              Stats sn2 = fab.stats();
              StatusReply s; s.active = fab.active_sequences(); s.ready = fab.ready_sequences();
              s.generated_tokens = sn2.generated_tokens; s.decode_steps = sn2.decode_steps;
              s.groups = 0; s.requests_admitted = sn2.requests_admitted;
              (void)sp->send_frame(FrameType::StatusReply, encode_status_reply(s));
            } else {
              reply_error(*sp, res.error().message);
            }
            break;
          }
          case FrameType::ExplainRequest: {
            auto eq = decode_explain_request(f.payload);
            ExplainReply erp;
            if (eq.ok()) {
              Explain ex = fab.explain(eq.value().sequence, eq.value().question);
              erp.text = ex.answer; erp.json = ex.to_json();
            } else { erp.text = "bad explain request"; erp.json = "{}"; }
            (void)sp->send_frame(FrameType::ExplainReply, encode_explain_reply(erp));
            break;
          }
          case FrameType::RollEpoch: {
            (void)fab.roll_epoch();
            Snapshot sn3 = fab.snapshot();
            StatusReply s3; s3.active = static_cast<std::uint32_t>(sn3.active); s3.ready = static_cast<std::uint32_t>(sn3.ready);
            s3.generated_tokens = sn3.stats.generated_tokens; s3.decode_steps = sn3.stats.decode_steps; s3.groups = 0;
            s3.requests_admitted = sn3.stats.requests_admitted; s3.stale_rejections = fab.stale_rejections(); s3.epoch = fab.epoch().value();
            (void)sp->send_frame(FrameType::StatusReply, encode_status_reply(s3));
            break;
          }
          case FrameType::Shutdown:
            return;
          default: reply_error(*sp, "unexpected message"); break;
        }
        auto next = sp->recv_frame();
        if (!next.ok()) break;
        f = next.value();
      }
    }
}

}  // namespace

// ===========================================================================
// Coordinator
// ===========================================================================
Result<void> run_coordinator(DecodeFabric& fab, int listen_port, int max_loops, std::atomic<bool>& running) {
  TcpListener listener;
  auto lr = listener.listen("127.0.0.1", listen_port);
  if (!lr.ok()) return failed<void>(ErrorCode::BackendError, "coordinator bind failed: " + lr.error().message);

  Coordinator co{fab, running, {}, {}, {}};
  std::thread accept_thread, schedule_thread;
  const auto accept_loop = [&]() {
    while (running) {
      if (!listener.wait(50)) continue;  // sees a stop without needing another connection
      auto conn = listener.accept();
      if (!conn.ok()) {
        if (!running) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        continue;
      }
      if (!running) break;
      for (auto it = co.sessions.begin(); it != co.sessions.end();) {
        if (!it->done) { ++it; continue; }
        it->thread.join();
        it = co.sessions.erase(it);
      }
      try {
        auto sp = std::make_shared<TcpConnection>(std::move(conn.value()));
        // A peer that does not read must not hold up scheduling for good.
        sp->set_send_timeout(10000);
        Coordinator::Session& session = co.sessions.emplace_back();
        session.conn = std::move(sp);
        try {
          session.thread = std::thread([&co, &session]() {
            try {
              co.serve(session.conn);
            } catch (const std::exception& e) {
              std::fprintf(stderr, "coordinator: connection ended: %s\n", e.what());
            }
            // The peer sees the end now, and a worker's work is queued again.
            WorkerId served;
            {
              std::lock_guard<std::mutex> lk(co.mu);
              for (const auto& kv : co.workers) if (kv.second == session.conn) served = kv.first;
            }
            if (served.is_valid()) co.drop_worker(served, session.conn);
            session.conn->interrupt();
            session.done = true;
          });
        } catch (...) {
          co.sessions.pop_back();
          throw;
        }
      } catch (const std::exception& e) {
        std::fprintf(stderr, "coordinator: connection refused: %s\n", e.what());
      }
    }
  };
  const auto schedule_loop = [&]() {
    // Deadlines and scheduling ages are measured on the fabric's monotonic
    // timeline (the coordinator's fabric uses the default MonotonicClock).
    // Scheduling at time 0 never expired a deadline.
    MonotonicClock clk;
    while (running) {
      try {
        for (const Dispatch& d : fab.schedule(clk.now())) co.dispatch(d);
      } catch (const std::exception& e) {
        std::fprintf(stderr, "coordinator: scheduling failed: %s\n", e.what());
      }
      if (running) std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
  };
  Result<void> outcome = Result<void>::success();
  try {
    accept_thread = std::thread(accept_loop);
    schedule_thread = std::thread(schedule_loop);
  } catch (const std::exception& e) {
    outcome = failed<void>(ErrorCode::BackendError, std::string("cannot start a thread: ") + e.what());
    running = false;
  }

  // Run until stopped or max_loops.
  long loops = 0;
  while (running) {
    if (max_loops >= 0 && loops >= max_loops) { running = false; break; }
    ++loops;
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  running = false;
  if (accept_thread.joinable()) accept_thread.join();
  // Nothing uses the fabric after this returns: the connections end, and the
  // threads that serve them are waited for.
  for (Coordinator::Session& session : co.sessions) session.conn->interrupt();
  if (schedule_thread.joinable()) schedule_thread.join();
  for (Coordinator::Session& session : co.sessions) session.thread.join();
  return outcome;
}

int coordinator_main(int argc, char** argv) {
  if (argc < 2) { std::fprintf(stderr, "usage: df-coordinator <port> [loops]\n"); return 2; }
  int port = std::atoi(argv[1]);
  if (port < 1 || port > 65535) { std::fprintf(stderr, "df-coordinator: bad port '%s'\n", argv[1]); return 2; }
  int loops = argc >= 3 ? std::atoi(argv[2]) : -1;
  // Runs until stopped, or for `loops` iterations when a count is given
  // (starting it stopped made a loop count exit at once).
  std::atomic<bool> running{true};
  DecodeFabric::Config cfg;
  cfg.group_limits.max_sequences = 64;
  DecodeFabric fab(cfg);
  auto r = run_coordinator(fab, port, loops, running);
  if (!r.ok()) { std::fprintf(stderr, "coordinator error: %s\n", r.error().message.c_str()); return 1; }
  return 0;
}

// ===========================================================================
// Worker
// ===========================================================================
int worker_main(int argc, char** argv) {
  if (argc < 6) { std::fprintf(stderr, "usage: df-worker <host> <port> <worker_id> <boot_id> <device_id> [--cuda]\n"); return 2; }
  std::string host = argv[1];
  int port = std::atoi(argv[2]);
  WorkerId wid = WorkerId::from(std::strtoull(argv[3], nullptr, 10));
  WorkerBootId boot = WorkerBootId::from(std::strtoull(argv[4], nullptr, 10));
  DeviceId dev = DeviceId::from(std::strtoull(argv[5], nullptr, 10));
  bool want_cuda = (argc >= 6 && std::string(argv[argc - 1]) == "--cuda");

  TcpConnection conn;
  // Retry connect: the coordinator may still be binding when the worker is
  // spawned. This is startup liveness, not a validation timeout.
  auto cr = conn.connect(host, port);
  for (int tries = 0; !cr.ok() && tries < 500; ++tries) {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    cr = conn.connect(host, port);
  }
  if (!cr.ok()) { std::fprintf(stderr, "worker connect failed: %s\n", cr.error().message.c_str()); return 1; }

  BackendKind kb = BackendKind::CPU;
  std::unique_ptr<DecodeExecutor> ex;
  if (want_cuda) {
#ifdef DECODEFABRIC_CUDA_ENABLED
    ex = std::make_unique<CudaDecodeExecutor>(dev, 0);
    kb = BackendKind::CUDA;
#else
    std::fprintf(stderr, "worker: CUDA not enabled in this build; using CPU\n");
    ex = std::make_unique<CpuDecodeExecutor>(dev);
#endif
  } else {
    ex = std::make_unique<CpuDecodeExecutor>(dev);
  }
  if (ex->device().supported_dtypes == 0) {
    // Registering would only make every step sent here fail.
    std::fprintf(stderr, "worker: the CUDA device is not available\n");
    return 1;
  }
  WorkerDescriptor w;
  w.id = wid; w.boot_id = boot; w.health = WorkerHealth::Healthy;
  w.device = ex->device(); w.advertised_capacity = 256;
  w.supported_models.push_back(make_supported_key(dev, kb));
  (void)conn.send_frame(FrameType::Hello, enc_worker(w));

  while (true) {
    auto f = conn.recv_frame();
    if (!f.ok()) break;
    Frame fr = f.value();
    if (fr.type == FrameType::ExecuteRequest) {
      // Prepare request: read-only on committed executor state.
      auto req = decode_execute_request(fr.payload);
      if (!req.ok()) { std::fprintf(stderr, "worker: bad request: %s\n", req.error().message.c_str()); return 1; }
      auto prep = [&]() -> Result<PreparedDecode> {
        try {
          return ex->prepare(req.value());
        } catch (const std::exception& e) {
          return failed<PreparedDecode>(ErrorCode::BackendError, e.what());
        }
      }();
      if (prep.ok()) {
        (void)conn.send_frame(FrameType::PreparedResult, encode_prepared_result(prep.value()));
      } else {
        PreparedDecode p;
        p.dispatch_id = req.value().dispatch_id; p.epoch = req.value().epoch;
        p.worker = req.value().worker; p.worker_boot = req.value().worker_boot;
        p.group_error = prep.error().code; p.group_error_message = prep.error().message;
        (void)conn.send_frame(FrameType::PreparedResult, encode_prepared_result(p));
      }
    } else if (fr.type == FrameType::CommitGrant) {
      auto grant = decode_commit_grant(fr.payload);
      if (!grant.ok()) { std::fprintf(stderr, "worker: bad grant: %s\n", grant.error().message.c_str()); return 1; }
      auto cres = [&]() -> Result<MemberReceipt> {
        try {
          return ex->commit(grant.value());
        } catch (const std::exception& e) {
          return failed<MemberReceipt>(ErrorCode::BackendError, e.what());
        }
      }();
      if (!cres.ok()) {
        // The coordinator waits for this step until it hears that it failed.
        const CommitGrant& g = grant.value();
        DecodeExecutionResult er;
        er.dispatch_id = g.dispatch; er.epoch = g.epoch; er.worker = g.worker; er.worker_boot = g.worker_boot;
        MemberOutcome mo;
        mo.sequence = g.sequence; mo.attempt = g.attempt; mo.generation = g.generation;
        mo.kind = MemberOutcomeKind::RetryableFailure; mo.retryable = true;
        mo.error_code = cres.error().code; mo.error_message = cres.error().message;
        er.outcomes.push_back(std::move(mo));
        (void)conn.send_frame(FrameType::ExecuteResult, encode_execute_result(er));
        continue;
      }
      ReceiptDecode rd;
      rd.dispatch_id = grant.value().dispatch;
      rd.epoch = grant.value().epoch;
      rd.worker = grant.value().worker;
      rd.worker_boot = grant.value().worker_boot;
      MemberReceipt mr = std::move(cres.value());
      mr.committed_at = TimePoint(0);
      rd.receipts.push_back(std::move(mr));
      (void)conn.send_frame(FrameType::CommitReceipt, encode_commit_receipts(rd));
    } else if (fr.type == FrameType::AbortPrepared) {
      auto ab = decode_abort_prepared(fr.payload);
      if (ab.ok()) (void)ex->abort(ab.value());
    } else if (fr.type == FrameType::Shutdown) {
      (void)conn.send_frame(FrameType::WorkerShutdownAck, {});
      break;
    }
  }
  return 0;
}

// ===========================================================================
// Client driver helper
// ===========================================================================
Result<SubmitAck> client_submit(const std::string& host, int port, const DecodeRequest& req) {
  TcpConnection c;
  auto cr = c.connect(host, port);
  if (!cr.ok()) return Result<SubmitAck>{cr.error()};
  auto sr = c.send_frame(FrameType::SubmitRequest, encode_submit_request(req));
  if (!sr.ok()) return Result<SubmitAck>{sr.error()};
  auto fr = c.recv_frame();
  if (!fr.ok()) return Result<SubmitAck>{fr.error()};
  if (fr.value().type != FrameType::SubmitAck) return Result<SubmitAck>{Error{ErrorCode::ProtocolMalformed, "expected SubmitAck"}};
  return decode_submit_ack(fr.value().payload);
}

Result<StatusReply> client_status(const std::string& host, int port) {
  TcpConnection c;
  auto cr = c.connect(host, port);
  if (!cr.ok()) return Result<StatusReply>{cr.error()};
  (void)c.send_frame(FrameType::StatusQuery, {});
  auto fr = c.recv_frame();
  if (!fr.ok()) return Result<StatusReply>{fr.error()};
  if (fr.value().type != FrameType::StatusReply) return Result<StatusReply>{Error{ErrorCode::ProtocolMalformed, "expected StatusReply"}};
  return decode_status_reply(fr.value().payload);
}

}  // namespace decodefabric
