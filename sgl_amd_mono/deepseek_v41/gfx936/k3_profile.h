// SPDX-License-Identifier: Apache-2.0
#pragma once

// One K3 launch contains the verify epilogue, all draft layers and sampling.
namespace k3_profile {
// The sharded schedule reuses the same timestamp slots as the original K3.
constexpr unsigned Sharded = 1, Multi = 2;
constexpr int Layers = 3, Steps = 5;
enum Prepare { Verify, History, CommitQuant, CommitProjection, CommitStore, PrepareCount };
enum Layer {
    Prefix, InputQuant, Qkv, Latent, Query, MlaSplit, MlaCombine, WoA, WoQuant, WoB,
    AttnPartials, AttnPost, AttnNorm, Router, TopK, Dispatch,
    Receive, WorkList, GateUp, Activation, Down, Publish, Combine,
    FfnPartials, FfnPost, FfnNorm, LayerCount
};
constexpr int Head = PrepareCount + Layers * LayerCount;
enum Output { HeadNorm = Head, Multicast, Ready, Vocab, Markov };
enum Sample { LocalBest, Vote, GlobalBest, SampleCount };
constexpr int Count = Markov + Steps * SampleCount;
} // namespace k3_profile
