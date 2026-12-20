# 517. 超级洗衣机

[力扣中国站原题](https://leetcode.cn/problems/super-washing-machines/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0501-0600.md)

[本题判题记录](https://leetcode.cn/problems/super-washing-machines/submissions/764053347/)已核对 120/120 个用例。运行时间 3 ms，击败 **82.35%**，内存 19.9 MB，击败 61.76%。 [查看同语言对比](../../官方判题.md)

每轮每台机器至多向相邻机器送一件衣服，求所有机器等量的最少轮数。

## 由跨边流量与单点外送量确定轮数

累加各机器相对平均值的差额。前缀差的绝对值是这条分界线必须传递的件数，再与单台机器的正盈余一起取最大值。

## 为什么成立

每条边每轮向指定方向至多过一件，向两边分发的机器每轮也只能送一件，得到两个下界。按净流方向安排发送，单出口机器在最后所需的若干轮连续发送，双出口的源头任意安排各件的去向。对中转机器，若还要连续发 t 轮，唯一上游最多还有 t 件没送到。它此时的库存等于平均量加 t 减去未收件数，至少有平均量那么多。只要有衣物需要移动，平均量就至少为一，因此这个安排可行。

## Python 3 实现

```python
class Solution:
    def findMinMoves(self, machines):
        avg, r = divmod(sum(machines), len(machines))
        if r:
            return -1
        flow = answer = 0
        for count in machines:
            extra = count - avg
            flow += extra
            answer = max(answer, abs(flow), extra)
        return answer
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

总数不能整除时无解。缺衣机器可以两边同时接收，单点下界取正盈余，不对它取绝对值。

本地通过 3 组公开输入和 22 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

贪心 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
