# 1764. 通过连接另一个数组的子数组得到一个数组

[力扣中国站原题](https://leetcode.cn/problems/form-array-by-concatenating-subarrays-of-another-array/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

判断能否在数组中按给定顺序找出若干不重叠的连续子数组，逐一等于各组。

## 对各段依次做最早结束的 KMP 匹配

为当前组计算最长相等真前后缀表，从上一组匹配结束的下一位起继续扫描。每组首次完整匹配后就切换到下一组。

## 为什么成立

KMP 失配时复用仍可能匹配的最长前缀，能找到最早结束的位置。用更早的匹配替换其他选择只会扩大剩余搜索范围，不会破坏可行性。

## Python 3 实现

```python
class Solution:
    def canChoose(self, groups, nums):
        i = 0
        for pat in groups:
            border = [0] * len(pat)
            j = 0
            for k in range(1, len(pat)):
                while j and pat[k] != pat[j]:
                    j = border[j - 1]
                if pat[k] == pat[j]:
                    j += 1
                border[k] = j
            j = 0
            while i < len(nums) and j < len(pat):
                x = nums[i]
                i += 1
                while j and x != pat[j]:
                    j = border[j - 1]
                if x == pat[j]:
                    j += 1
            if j != len(pat):
                return False
        return True
```

时间为 O(n+L)，L 为各组总长度，辅助空间为 O(g)，g 为最长组长度。

## 边界与验证

同一段内值可重复，失败时不能直接从下一个未读元素重新开始。不同组之间允许留空隙。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 双指针 · 字符串匹配

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
