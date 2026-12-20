# 87. 扰乱字符串

[力扣中国站原题](https://leetcode.cn/problems/scramble-string/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0001-0100.md)

[本题判题记录](https://leetcode.cn/problems/scramble-string/submissions/764035792/)已核对 290/290 个用例。运行时间 5 ms，击败 **98.75%**，内存 19.9 MB，击败 75.00%。 [查看同语言对比](../../官方判题.md)

字符串可以递归分成两段并选择是否交换两段，判断第一串能否变为第二串。

## 按两段起点和长度记忆化搜索

状态用两段起点和公共长度表示。枚举第一段长度 k，同时维护对应正序前缀及交换后后缀的字符计数差。只有计数相等才继续递归。

## 为什么成立

任意扰乱过程的第一步都有一个切分点，且只可能交换或保持两段顺序。这两类分支覆盖所有情况。字符多重集合不会被交换改变，所以计数不等的分支一定失败。

## Python 3 实现

```python
from functools import cache


class Solution:
    def isScramble(self, s1: str, s2: str) -> bool:
        if s1 == s2:
            return True
        if sorted(s1) != sorted(s2):
            return False

        @cache
        def possible(i, j, size):
            if s1[i : i + size] == s2[j : j + size]:
                return True
            normal, swapped = [0] * 26, [0] * 26
            for k in range(1, size):
                x = ord(s1[i + k - 1]) - 97
                normal[x] += 1
                swapped[x] += 1
                normal[ord(s2[j + k - 1]) - 97] -= 1
                swapped[ord(s2[j + size - k]) - 97] -= 1
                if (
                    not any(normal)
                    and possible(i, j, k)
                    and possible(i + k, j + k, size - k)
                ):
                    return True
                if (
                    not any(swapped)
                    and possible(i, j + size - k, k)
                    and possible(i + k, j, size - k)
                ):
                    return True
            return False

        return possible(0, 0, len(s1))
```

时间为 O(n⁴) 上界，辅助空间为 O(n³)。

## 边界与验证

字母种类相同还不够，出现次数也要相同。即便次数相同也只是必要条件，仍需检查两段是否分别可行。

本地通过 3 组公开输入和 32 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
