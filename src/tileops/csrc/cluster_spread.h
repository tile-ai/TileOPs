// A kernel that does nothing: the stand-in the cluster occupancy query reads.
namespace tileops {
extern "C" __global__ void spread() {}
}  // namespace tileops
