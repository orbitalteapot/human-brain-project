# One brain across several machines — design

The owner's proposal: give the core — workspace, memory, self, choosing — the whole
DGX Spark, and run the other regions on other machines. Measured here first, because
whether it pays depends on where the weight and the work actually are.

## Where the brain is heavy (measured)

At the `spark` preset (model_dim 2816, 4.11B parameters):

| Region | Parameters | Share | Training state | Forward compute* |
|---|---|---|---|---|
| Vision | 1.10B | 27% | 8.1 GB | **~74%** |
| Speaking (Broca) | 0.78B | 19% | 5.8 GB | ~14% |
| Hearing | 0.67B | 16% | 5.0 GB | small |
| Workspace | 0.66B | 16% | 4.9 GB | ~3% |
| Reading | 0.51B | 12% | 3.8 GB | ~8% |
| Memory, prediction, self, association, curiosity, choosing, drives, thalamus, brainstem | 0.40B together | 10% | 3.0 GB | a few % |

\* FLOPs of one forward pass with full-size inputs (8 frames of 112 px, 256 tokens) at
model_dim 512; the shares at full width are of the same order, because the per-region
token counts (1,568 patch tokens for vision against ~50 workspace tokens) drive them.

Weights and optimizer are ~30 GB of the ~96 GB a Spark job can use; the rest is
activations, and activations follow compute. **Vision is where the Spark's time and
memory go.** The core the owner wants to grow is about a tenth of the parameters and a
few percent of the compute.

## What crosses the network

Regions meet in the workspace through small token sets, not by sharing layers. Vision
hands the workspace its object slots: 12 × 2,816 numbers per window = **68 KB** in bf16.
A step of 160 windows sends ~11 MB forward and ~11 MB of gradients back: **~0.2 s on
1 GbE**, ~0.5 s on Wi-Fi, against a step of roughly 24 s. The top-down context the core
sends back to a sense is under 1 MB a step. Video frames never cross the network: the
vision machine reads the transcoded archive from its own disk or shared storage.

## Placement — computed, not configured

From each enrolled device's measured capabilities (the body schema): the heaviest
region goes to the strongest GPU that can hold it, and so on down; the core always
stays on the coordinator. With the owner's machines this comes out as:

| Machine | Regions | Why |
|---|---|---|
| DGX Spark | workspace, memory, self, choosing, prediction, drives, thalamus, brainstem, association, curiosity, reading, speaking | the core, plus language, which the teacher distils into |
| 32 GB GPU PC | vision | ~74% of the compute; 8 GB of state plus activations with checkpointing |
| 16 GB GPU PC | hearing, and the teacher at 4-bit (~5.5 GB for 9B) | both fit; hearing is light |
| CPU PCs | decoding and transcoding the archive, vocabulary counting, aux brains | no training |
| Phones | aux brains | no training |

**What it buys:** with vision off the Spark, the step time becomes the slower of the
two machines rather than their sum — roughly 3–4× more steps per day if the 32 GB card
keeps pace — or the same speed with a core several times larger. The memory vision's
activations held becomes room for the core, including a frozen large language model
inside it if that option is taken.

## How a step works

1. Each region machine reads its own modality for the step's windows (the same window
   ids, from the shared index).
2. Per window: the region runs forward with the core's top-down context from the
   previous window and sends its tokens; the core runs. The batch is split into 2–4
   micro-batches and pipelined, so neither machine waits for the other.
3. After the core's backward, it sends each region the gradient of the loss with
   respect to that region's tokens; the region adds its own local objectives
   (reconstruction, identity, CTC), runs backward and steps its own optimizer.
4. Checkpoints are taken at the same step on every machine and assembled into one
   `brain.pt`, so a brain trained across machines can be loaded on one.

**Trade-off, chosen deliberately:** the top-down context a remote sense receives is
detached — the sense still learns to use it, but the core no longer receives gradient
through it telling it what context would have helped that sense. Everything else is
the same computation as on one machine. A test will hold the one-machine and the
split-brain gradients equal on every parameter except that path.

**If a region machine disappears**, training pauses and resumes when it returns (or the
owner moves the region back to the Spark at a smaller batch); it never continues with a
sense silently missing.

Traffic uses the existing encrypted transport between enrolled devices. Nothing here
lets the being place, move or start regions; placement is the owner's training run.
