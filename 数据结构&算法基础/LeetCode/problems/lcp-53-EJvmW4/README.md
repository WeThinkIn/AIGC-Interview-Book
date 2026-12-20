# LCP 53. 守护太空城

[力扣中国站原题](https://leetcode.cn/problems/EJvmW4/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

已知各舱室受到冲击的时刻，单独或与相邻舱室一起开启屏障，求阻挡全部冲击的最少能量。

## 沿舱室方向扫描，把五个时刻压成掩码

将每个舱室的受击时刻编码成二进制掩码。当前舱室与左、右邻居共用屏障的时刻不能重叠，剩下的受击时刻用单独屏障保护。连续的一段时间只需要支付一次启动费用。

## 为什么成立

左右联合屏障一旦确定，单独屏障跳过空闲时刻不会更贵，因为多启动一次只比维持多付一单位。左右和单独三类覆盖互斥，枚举相邻联合屏障的所有不相交掩码就涵盖了最优方案。n 为冲击次数，L 为舱室数，T 至多为 5。

## Python 3 实现

```python
class Solution:
    def defendSpaceCity(self, time, position):
        need = [0] * (max(position) + 1)
        for t, x in zip(time, position):
            need[x] |= 1 << (t - 1)
        limit = 1 << max(time)
        starts = [(mask & ~(mask << 1)).bit_count() for mask in range(limit)]
        single = [m.bit_count() + starts[m] for m in range(limit)]
        pair = [m.bit_count() + starts[m] * 2 for m in range(limit)]
        valid = [(l, r, l | r) for l in range(limit) for r in range(limit) if not l & r]
        inf = 10**9
        dp = [0] + [inf] * (limit - 1)
        for events in need:
            nxt = [inf] * limit
            for left, right, covered in valid:
                cost = dp[left] + pair[right] + single[events & ~covered]
                if cost < nxt[right]:
                    nxt[right] = cost
            dp = nxt
        return dp[0]
```

时间为 O(n + L·3ᵀ + 4ᵀ)，辅助空间为 O(L + 3ᵀ)。

## 边界与验证

左侧联合屏障已经由上个舱室付费。右侧联合屏障的掩码可以包含未受冲击的时刻，因为维持一次可能比重启更省。

本地通过 2 组公开输入和 120 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 动态规划 · 位掩码

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
