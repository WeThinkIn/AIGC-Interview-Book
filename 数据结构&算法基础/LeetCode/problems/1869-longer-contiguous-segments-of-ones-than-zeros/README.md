# 1869. 哪种连续子字符串更长

[力扣中国站原题](https://leetcode.cn/problems/longer-contiguous-segments-of-ones-than-zeros/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

判断最长连续一的长度是否严格大于最长连续零的长度。

## 同步记录两种字符的最长连续段

跟踪以当前位置结尾的连续段长度，遇到字符变化时从一开始。分别记录零和一的最大长度。

## 为什么成立

每段的最后一个位置都会得到整段长度，遍历所有位置就考察了所有连续段，两个最大值可直接比较。

## Python 3 实现

```python
class Solution:
    def checkZeroOnes(self, s):
        best = [0, 0]
        last = ""
        length = 0
        for x in s:
            length = length + 1 if x == last else 1
            last = x
            j = x == "1"
            if length > best[j]:
                best[j] = length
        return best[1] > best[0]
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

未出现的字符对应长度为零。相等时返回假。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
