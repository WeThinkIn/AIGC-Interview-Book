# LCR 167. 招式拆解 I

[力扣中国站原题](https://leetcode.cn/problems/zui-chang-bu-han-zhong-fu-zi-fu-de-zi-zi-fu-chuan-lcof/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

求连续且无重复字符的最长片段长度。空串答案为零，空格和符号也要参与去重。

## 按字符的上次位置跳过冲突

窗口用半开区间 [left, end) 表示。after[c] 存的是上一次读到字符 c 后，左端必须到达的位置。读新字符时只在这个位置更靠右时更新 left，就能一次跳过冲突。

手推 abba。读完前两个字符，窗口是 ab。第二个 b 把左端推到下标 2。最后一个 a 的旧位置在下标 0，已经离开窗口，左端必须留在 2。最后的窗口为 ba，答案是 2。

## 为什么成立

加入一个字符前，窗口内各字符互异。加入后唯一可能冲突的是刚读入的字符。如果上次出现落在窗口内，左端必须越过它，且越过这一处就足够。由此每一步都保留以当前字符结尾的最长合法后缀，各步最大值就是全局答案。

## Python 3 实现

```python
from collections import defaultdict


class Solution:
    def dismantlingAction(self, s: str) -> int:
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

时间为 ASCII 下 O(n)，辅助空间为 ASCII 下 O(1)。

## 边界与验证

把 left 直接赋成 after[c] 会在 abba 的最后一步向左回退。测试穷举由 a、b 与空格组成、长度不超过 7 的字符串，并与所有连续子串比较。

本地通过 3 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 字符串 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
