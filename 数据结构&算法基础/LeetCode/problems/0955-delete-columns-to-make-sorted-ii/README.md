# 955. 删列造序 II

[力扣中国站原题](https://leetcode.cn/problems/delete-columns-to-make-sorted-ii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

删除尽量少的整列，使剩余字符串组成的数组按字典序非递减。

## 只比较仍有相同前缀的相邻行

从左到右维护尚未分出大小的相邻行。当前列若令其中任一对逆序就删除，否则保留并移除严格有序的行对。

## 为什么成立

相同前缀之后的首处差异决定字典序，逆序一旦保留就无法用后续列修正。安全列只会减少后续限制，保留它不会使答案变差。

## Python 3 实现

```python
class Solution:
    def minDeletionSize(self, strs):
        pending = list(range(len(strs) - 1))
        removed = 0
        for col in zip(*strs):
            if any(col[i] > col[i + 1] for i in pending):
                removed += 1
            else:
                pending = [i for i in pending if col[i] == col[i + 1]]
                if not pending:
                    break
        return removed
```

时间为 O(mn)，辅助空间为 O(m)。

## 边界与验证

已严格有序的相邻行后面可以出现逆序字符。相同的两行不要求严格分出大小。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
