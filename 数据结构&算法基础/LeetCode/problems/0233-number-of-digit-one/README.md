# 233. 数字 1 的个数

[力扣中国站原题](https://leetcode.cn/problems/number-of-digit-one/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0201-0300.md)

[本题判题记录](https://leetcode.cn/problems/number-of-digit-one/submissions/764039938/)已核对 38/38 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.1 MB，击败 56.16%。 [查看同语言对比](../../官方判题.md)

统计从零到给定上界的所有整数中数字一的出现次数。

## 把每个十进制位的计数拆成整周期和尾段

对当前位权 p，每连续 10p 个从零对齐的数就有 p 次出现一。末尾不足一整段的部分，只有偏移位于 [p,2p) 内的数才贡献一次。

## 为什么成立

逐位统计时每一个数字一恰好属于一个位权。完整周期和不足一个周期的尾段覆盖从零开始的全部 n+1 个数，因此相加得到总次数。

## Python 3 实现

```python
class Solution:
    def countDigitOne(self, num):
        place = 1
        answer = 0
        while place <= num:
            blocks, tail = divmod(num + 1, place * 10)
            answer += blocks * place + min(place, max(0, tail - place))
            place *= 10
        return answer
```

时间为 O(log(n+1))，辅助空间为 O(1)。

## 边界与验证

使用 num+1 做长度能避免漏掉上界本身。尾段贡献最少为零、最多为当前位权。

本地通过 2 组公开输入和 70 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

递归 · 数学 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
