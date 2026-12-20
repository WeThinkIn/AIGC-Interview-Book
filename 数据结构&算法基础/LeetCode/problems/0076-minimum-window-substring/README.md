# 76. 最小覆盖子串

[中国站原题](https://leetcode.cn/problems/minimum-window-substring/) · 子串 · 困难 · [主实现](solution.py) · [对照实现](alternative.py) · [题单](../../README.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/minimum-window-substring/submissions/764032186/)已核对 268/268 个用例。运行时间 28 ms，击败 **100.00%**，内存 19.3 MB，击败 98.66%。 [查看同语言对比](../../官方判题.md)

在文本 s 中找最短连续片段，使它按重数覆盖模式串 t 中的全部字符。

## 缺少的字符份数归零后再收缩

缺口表从 t 的频次开始递减，负数表示多余。只在加入仍有缺口的字符时减少总缺口。全部凑齐后，左端跳过无关或多余的字符，记录当前答案，再主动移走一个必需字符。

## 为什么成立

第一次停下的左端不可再右移，否则会缺少该字符。这样得到当前右端的最短覆盖区间。继续保留这个左端只会使下一轮更长，所以可以移除它并寻找下一个覆盖。d 为模式串不同字符数。

## Python 3

```python
from collections import Counter


class Solution:
    def minWindow(self, s: str, t: str) -> str:
        if not t or len(t) > len(s):
            return ""
        need = Counter(t)
        missing, left = len(t), 0
        start, size = 0, len(s) + 1
        for end, char in enumerate(s, 1):
            if char not in need:
                continue
            if need[char] > 0:
                missing -= 1
            need[char] -= 1
            if missing:
                continue
            while s[left] not in need or need[s[left]] < 0:
                if s[left] in need:
                    need[s[left]] += 1
                left += 1
            if end - left < size:
                start, size = left, end - left
            need[s[left]] += 1
            left += 1
            missing += 1
        return s[start : start + size] if size <= len(s) else ""
```

时间为 期望 O(n + m)，辅助空间为 O(d) 加返回子串。

## 对照实现 · 用定长计数表维护窗口缺口

正计数表示仍缺多少个字符，负计数表示多出来的数量。缺口清零就向右收缩左边界，直到左边字符不可再删。若窗口已和目标等长，立即结束。

每次只去掉计数富余的字符，得到当前右端点下最短的覆盖窗口。之后再移去一个必需字符，等待后续右端点补齐。

时间为 O(|s|+|t|)，辅助空间为 O(1) 固定字符集。题目只含英文字母，直接用字符编码索引。若输入允许任意 Unicode，改用字典。

```python
class Solution:
    def minWindow(self, s, t):
        if len(s) < len(t) or not t:
            return ""
        need = [0] * 128
        for c in t:
            need[ord(c)] += 1
        left = best = 0
        minimum = len(s) + 1
        missing = len(t)
        for end, c in enumerate(s, 1):
            i = ord(c)
            if need[i] > 0:
                missing -= 1
            need[i] -= 1
            if missing:
                continue
            j = ord(s[left])
            while need[j] < 0:
                need[j] += 1
                left += 1
                j = ord(s[left])
            if end - left < minimum:
                best, minimum = left, end - left
                if minimum == len(t):
                    break
            need[j] += 1
            left += 1
            missing = 1
        return "" if minimum > len(s) else s[best : best + minimum]
```

## 边界与验证

若 t 为 AAB，只有一个 A 的窗口仍然不够。右端采用开区间，长度应为 end−left。

本地已核对 3 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 滑动窗口最大值](../0239-sliding-window-maximum/README.md) · [下一题 · 最大子数组和](../0053-maximum-subarray/README.md)
