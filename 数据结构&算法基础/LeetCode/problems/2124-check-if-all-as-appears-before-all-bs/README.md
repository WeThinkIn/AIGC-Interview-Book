# 2124. 检查是否所有 A 都在 B 之前

[力扣中国站原题](https://leetcode.cn/problems/check-if-all-as-appears-before-all-bs/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

判断字符串中是否所有 a 都排在所有 b 之前。

## 检查是否有从 b 到 a 的转折

直接查找相邻的两个字符 ba，找不到时返回真。

## 为什么成立

如果某个 b 后面存在 a，那么从该 b 起找到的第一个 a 前面一定是 b。反过来，出现 ba 就直接违反顺序。

## Python 3 实现

```python
class Solution:
    def checkString(self, s):
        return "ba" not in s
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

字符串只含一种字符时也满足要求。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
