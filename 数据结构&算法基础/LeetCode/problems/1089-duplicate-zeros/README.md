# 1089. 复写零

[力扣中国站原题](https://leetcode.cn/problems/duplicate-zeros/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

在固定长度数组中把每个零复写一次，其后元素后移，超出末尾的部分丢弃。

## 从右往左写回虚拟扩展数组

先把零的个数加入原长度，得到完全扩展后的虚拟末位。从右向左遍历源数组，遇到零连续写两次，只在目标下标进入原数组范围后真正写入。

## 为什么成立

每个元素在扩展序列中的位置都不早于原位置，倒序写入不会覆盖尚未读取的值。超出范围的虚拟位置恰好就是应丢弃的后缀。

## Python 3 实现

```python
class Solution:
    def duplicateZeros(self, arr):
        j = len(arr) + arr.count(0) - 1
        for i in range(len(arr) - 1, -1, -1):
            x = arr[i]
            if j < len(arr):
                arr[j] = x
            j -= 1
            if x == 0:
                if j < len(arr):
                    arr[j] = 0
                j -= 1
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

最后一个能写入的零可能只保留一份，因此两次写入都要分别判断边界。题目要求原地修改，无需返回数组。

本地通过 2 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 双指针

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
