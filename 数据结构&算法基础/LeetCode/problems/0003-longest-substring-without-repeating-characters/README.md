# 3. 无重复字符的最长子串

[力扣中国站原题](https://leetcode.cn/problems/longest-substring-without-repeating-characters/) · 中等 · 滑动窗口 · [主实现](solution.py) · [对照实现](alternative.py) · [同类题](../../Hot100.md)

本次实测优先选用[主实现](solution.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/longest-substring-without-repeating-characters/submissions/764025693/)已核对 1036/1036 个用例。运行时间 93 ms，击败 **99.96%**，内存 19.8 MB，击败 41.52%。 [查看同语言对比](../../官方判题.md)

求连续且无重复字符的最长片段长度。空串答案为零，空格和符号也要参与去重。

## 按字符的上次位置跳过冲突

窗口用半开区间 `[left, end)` 表示。`after[c]` 存的是上一次读到字符 `c` 后，左端必须到达的位置。读新字符时只在这个位置更靠右时更新 `left`，就能一次跳过冲突。

手推 `abba`。读完前两个字符，窗口是 `ab`。第二个 `b` 把左端推到下标 2。最后一个 `a` 的旧位置在下标 0，已经离开窗口，左端必须留在 2。最后的窗口为 `ba`，答案是 2。

## 为什么成立

加入一个字符前，窗口内各字符互异。加入后唯一可能冲突的是刚读入的字符。如果上次出现落在窗口内，左端必须越过它，且越过这一处就足够。由此每一步都保留以当前字符结尾的最长合法后缀，各步最大值就是全局答案。

## Python 3 实现

完整实现可直接在对应题目的 Python 3 编辑器中使用。

```python
from collections import defaultdict


class Solution:
    def lengthOfLongestSubstring(self, s: str) -> int:
        # after[c] 是字符 c 上一次出现位置的后一位。
        after = [0] * 128 if s.isascii() else defaultdict(int)
        left = best = 0
        for end, c in enumerate(map(ord, s), 1):
            if after[c] > left:
                left = after[c]
            after[c] = end
            if end - left > best:
                best = end - left
        return best
```

时间复杂度为 `ASCII 下 O(n)`，辅助空间为 `ASCII 下 O(1)`。

ASCII 分支只分配 128 个槽，直接索引。非 ASCII 分支用字典保存出现过的字符，按哈希操作平均常数时间计算，辅助空间为 `O(d)`，`d` 是不同字符数。两种分支都按 Python 字符计数。若业务按用户可见字符计数，还需先划分字素簇。

可对照[另一种写法](alternative.py)，只用字典记录位置。 该版本的[官方记录](https://leetcode.cn/problems/longest-substring-without-repeating-characters/submissions/764026162/)显示运行时间击败 99.21%，内存击败 14.82%。

## 对照实现 · 用字典适应不同字符集

字典只保存见过的字符及其最近下标。若上次位置仍在窗口中，左端移到该位置的下一格。可直接处理 Unicode 字符，期望时间 O(n)，辅助空间 O(d)，d 为不同字符数。

```python
class Solution:
    def lengthOfLongestSubstring(self, s: str) -> int:
        last = {}
        left = best = 0
        for right, char in enumerate(s):
            previous = last.get(char, -1)
            if previous >= left:
                left = previous + 1
            last[char] = right
            width = right - left + 1
            if width > best:
                best = width
        return best
```

## 边界与验证

把 `left` 直接赋成 `after[c]` 会在 `abba` 的最后一步向左回退。测试穷举由 `a`、`b` 与空格组成、长度不超过 7 的字符串，并与所有连续子串比较。

主实现已通过本地测试。力扣中国站官方通过。 [提交 764025693](https://leetcode.cn/problems/longest-substring-without-repeating-characters/submissions/764025693/) 的运行时间击败 99.96%，内存击败 41.52%。 [查看验证记录](verification.json)

[回到题解目录](../../README.md) · [两种实现的本地对比](../../本地对比.md) · [复习相关原理](../../../06_算法思想与AI应用高频考点.md#q-015)
