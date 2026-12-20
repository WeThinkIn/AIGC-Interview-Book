# 600. 不含连续1的非负整数

[力扣中国站原题](https://leetcode.cn/problems/non-negative-integers-without-consecutive-ones/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0501-0600.md)

[本题判题记录](https://leetcode.cn/problems/non-negative-integers-without-consecutive-ones/submissions/764149214/)已核对 527/527 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.1 MB，击败 80.43%。 [查看同语言对比](../../官方判题.md)

统计从零到 n 的整数中，二进制没有相邻两个一的数量。

## 按首次低于上界的二进制位分类

预先算出每个长度的合法位串数。高位向低位扫描 n，每遇到一，就把这一位改成零，累加其后任意合法后缀的数量。

## 为什么成立

合法位串按起始零或一零分类得到斐波那契递推。每个小于 n 的合法数恰有一个首次变小的位置，因此只会计一次。上界出现连续一后，其相等前缀不再可行。

## Python 3 实现

```python
class Solution:
    def findIntegers(self, n):
        width = n.bit_length()
        ways = [1, 2]
        for _ in range(2, width):
            ways.append(ways[-1] + ways[-2])
        answer = 0
        prev = 0
        for i in range(width - 1, -1, -1):
            if n & (1 << i):
                answer += ways[i]
                if prev:
                    return answer
                prev = 1
            else:
                prev = 0
        return answer + 1
```

时间为 O(log n)，辅助空间为 O(log n)。

## 边界与验证

补前导零可以统一串长。若上界本身合法，最后还要把它计入。

本地通过 3 组公开输入和 50 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
