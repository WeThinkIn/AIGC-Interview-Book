# 458. 可怜的小猪

[力扣中国站原题](https://leetcode.cn/problems/poor-pigs/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/poor-pigs/submissions/764050529/)已核对 26/26 个用例。运行时间 0 ms，击败 **100.00%**，内存 19 MB，击败 76.84%。 [查看同语言对比](../../官方判题.md)

要区分 buckets 种可能，单个观测维度能表示完整轮次数加一种状态，求最少需要几个维度。

## 比较独立观测能区分的状态总数

用总时长整除一轮耗时，再加一得到每个维度能取的状态数。从一种可能起逐次乘以这个数，直到覆盖全部编号。

## 为什么成立

若单个维度有 s 个取值，d 个维度至多区分 s 的 d 次幂种结果。将编号表示成 d 位的 s 进制数即可达到这个计数上界。

## Python 3 实现

```python
class Solution:
    def poorPigs(self, buckets, minutesToDie, minutesToTest):
        states = minutesToTest // minutesToDie + 1
        capacity = 1
        amount = 0
        while capacity < buckets:
            capacity *= states
            amount += 1
        return amount
```

时间为 O(log buckets)，辅助空间为 O(1)。

## 边界与验证

只有一个编号时答案是零。整数连乘避免恰好达到整次幂时的浮点取整偏差。

本地通过 2 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数学 · 动态规划 · 组合数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
