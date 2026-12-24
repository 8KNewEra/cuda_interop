#ifndef CPU_CORES_H
#define CPU_CORES_H

// CPU の P コア / E コア（docs/DECODE_CORE.md 4.6「作業スレッドの本数」）
//   Windows: GetSystemCpuSetInformation の EfficiencyClass で分ける（いちばん大きい組 = P コア、残り = E コア）。
//   スレッドを組に割り当てるのは SetThreadSelectedCpuSets（その組のどれかのコアで動く。どのコアかは Windows が決める）。
//   P / E の分かれていない CPU とほかの OS は hybrid = false（割り当てない）
struct CpuCores {
    bool hybrid = false;   // P コアと E コアがある
    int  pCount = 0;       // P コアの論理プロセッサの数（hybrid でなければ全部）
    int  eCount = 0;       // E コアの論理プロセッサの数（hybrid でなければ 0）
    int  total  = 1;
};
const CpuCores& cpuCores();

enum class CoreKind { Any, P, E };
// 呼んだスレッドを P コア / E コアの組に割り当てる。hybrid でない・Any・失敗したら false（何もしない）
bool bindCurrentThread(CoreKind kind);

#endif // CPU_CORES_H
