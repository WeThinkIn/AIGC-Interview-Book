# 135. 分发糖果

[力扣中国站原题](https://leetcode.cn/problems/candy/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0101-0200.md)

[本题判题记录](https://leetcode.cn/problems/candy/submissions/764037958/)已核对 1006/1006 个用例。运行时间 32 ms，击败 **98.63%**，内存 25.5 MB，击败 36.82%。 [查看同语言对比](../../官方判题.md)

每个孩子至少一颗糖，较高分者比相邻低分者多拿糖，求所需总量的最小值。

## 用连续升降长度计算最少糖果

上升时逐人加一，记录到达峰顶前的上升边数。下降段每多一条边，就把该段扩成从大到小的连续整数。若下降长度超过峰顶原有的上升长度，峰顶还要再加一。

## 为什么成立

严格下降 d 步的峰后部分至少需要 d 到 1 颗，较长度 d−1 时恰好多 d 颗。峰顶至少是两侧严格坡长较大值再加一，额外增量正好由比较得到。

## Python 3 实现

```python
class Solution:
    def candy(self, ratings):
        total = 1
        up = down = peak = 0
        for i in range(1, len(ratings)):
            if ratings[i] > ratings[i - 1]:
                up += 1
                peak = up
                down = 0
                total += up + 1
            elif ratings[i] == ratings[i - 1]:
                up = down = peak = 0
                total += 1
            else:
                up = 0
                down += 1
                total += down + (down > peak)
        return total
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

相邻同分无需比较糖果个数，此时应将两边计数和此前的峰值一起清零。

本地通过 2 组公开输入和 829 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

贪心 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
