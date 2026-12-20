# 466. 统计重复个数

[力扣中国站原题](https://leetcode.cn/problems/count-the-repetitions/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/count-the-repetitions/submissions/764050979/)已核对 49/49 个用例。运行时间 1 ms，击败 **72.73%**，内存 19.3 MB，击败 22.73%。 [查看同语言对比](../../官方判题.md)

重复第一串若干次，从中保序选字符，求最多能得到多少份由第二串重复指定次数形成的完整字符串。

## 按整块扫描并跳过重复匹配状态

每遍读完第一串，记录第二串目前已匹配的前缀长度、已读块数和已完成的第二串数量。前缀长度再次相同时直接跳过剩下的整轮循环。

## 为什么成立

对同一未完成前缀，扫描下一块时的每一步匹配都确定，完成数量的增量也确定。因此两个相同状态之间的转移可重复应用。每次尽早匹配能留下最多可用字符。

## Python 3 实现

```python
class Solution:
    def getMaxRepetitions(self, s1, n1, s2, n2):
        if not set(s2) <= set(s1):
            return 0
        seen = {0: (0, 0)}
        j = done = blocks = 0
        while blocks < n1:
            for c in s1:
                if c == s2[j]:
                    j += 1
                    if j == len(s2):
                        done += 1
                        j = 0
            blocks += 1
            if j in seen:
                old, matched = seen[j]
                cycles = (n1 - blocks) // (blocks - old)
                blocks += cycles * (blocks - old)
                done += cycles * (done - matched)
            else:
                seen[j] = (blocks, done)
        return done // n2
```

时间为 O(|s₁|·|s₂|)，辅助空间为 O(|s₁|+|s₂|)。

## 边界与验证

记录初始空前缀以识别从开头就循环的情况。最后只计算完整的重复组，舍去不足一组的部分。

本地通过 2 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

双指针 · 字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
