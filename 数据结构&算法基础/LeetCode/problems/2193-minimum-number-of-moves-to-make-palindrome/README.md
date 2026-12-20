# 2193. 得到回文串的最少操作次数

[力扣中国站原题](https://leetcode.cn/problems/minimum-number-of-moves-to-make-palindrome/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

每次可以交换相邻字符，求把给定字符串变成回文串的最少交换次数。

## 将同字符首尾配对，统计目标下标的逆序数

同字符的最左、最右出现位置依次配成一对。按每对左端点出现的顺序从外向内安排回文位置，单独剩下的字符放中间。用树状数组计算目标下标序列的逆序数。

## 为什么成立

同字符保持原有次序就不需要相互跨越，所以首尾配对最优。若两对的左端点按先后排好，把先出现的那对放外层能少一次左端交叉，右端至多多一次交叉，左右端之间的次序不变。消去所有这样的逆序后，所需相邻交换次数就是目标排列的逆序数。

## Python 3 实现

```python
from collections import defaultdict, deque


class Solution:
    def minMovesToMakePalindrome(self, s):
        n = len(s)
        positions = defaultdict(deque)
        for i, ch in enumerate(s):
            positions[ch].append(i)
        target = [-1] * n
        left = 0
        for i, ch in enumerate(s):
            if target[i] >= 0:
                continue
            group = positions[ch]
            group.popleft()
            if group:
                j = group.pop()
                target[i] = left
                target[j] = n - 1 - left
                left += 1
            else:
                target[i] = n // 2
        bit = [0] * (n + 1)
        ans = 0
        for x in reversed(target):
            i = x
            while i:
                ans += bit[i]
                i -= i & -i
            i = x + 1
            while i <= n:
                bit[i] += 1
                i += i & -i
        return ans
```

时间为 O(n log(n+1))，辅助空间为 O(n)。

## 边界与验证

题目保证可组成回文，至多一个字符出现奇数次。单独剩下的位置应直接放在中心。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 树状数组 · 双指针 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
