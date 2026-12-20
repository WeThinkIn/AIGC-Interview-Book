# 818. 赛车

[力扣中国站原题](https://leetcode.cn/problems/race-car/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

从零位置和单位速度出发，求按加速或反向规则恰好到达目标的最少指令数。

## 按首次折返的位置划分剩余距离

连续加速 n 次到达 2ⁿ−1。取刚能越过目标的 n，比较越过后掉头，以及少加速一次、向后走 j 次再掉头的两类方案。剩余距离用缓存解决。

## 为什么成立

两次反向间的连续加速位移必为二的幂减一，反向后速度大小重置为一。把同向的加速段调换次序不改变总位移。最优方案可先尝试刚越过目标的段，或把不越界的最长段排在前面，再选更短的反向段。各分支还需走的距离都严格减小。

## Python 3 实现

```python
from functools import cache


class Solution:
    def racecar(self, target):
        @cache
        def best(t):
            n = t.bit_length()
            full = (1 << n) - 1
            if full == t:
                return n
            answer = n + 1 + best(full - t)
            short = 1 << (n - 1)
            for j in range(n - 1):
                remain = t - short + (1 << j)
                if n + j + 1 + remain.bit_length() >= answer:
                    continue
                answer = min(answer, n + j + 1 + best(remain))
            return answer

        return best(target)
```

时间为 O(T log T) 上界，T 为目标位置，辅助空间为 O(T)。

## 边界与验证

正好抵达时不再反向。j 可以为零，即连续两次反向来重置同向速度。剩余距离的二进制位数给出了所需指令数的下界。

本地通过 2 组公开输入和 200 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

动态规划 · A* 搜索 · Heuristic Search

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
