# 1537. 最大得分

[力扣中国站原题](https://leetcode.cn/problems/get-the-maximum-score/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

可在两个递增数组的共同值处切换路径，求完整走到末尾的最大得分。

## 在公共值处合并两条路径的最优前缀

双指针合并扫描，分别累积沿两条路径到当前位置的最优得分。遇到公共值时选较高前缀，再加一次该值，并同步两边状态。

## 为什么成立

公共值是仅有的换路机会，抵达相同值之后允许选择的后续路径一致，较小前缀一定不优。两个公共值之间没有切换机会，直接累加即可。

## Python 3 实现

```python
class Solution:
    def maxSum(self, nums1, nums2):
        i = j = left = right = 0
        while i < len(nums1) and j < len(nums2):
            x, y = nums1[i], nums2[j]
            if x < y:
                left += x
                i += 1
            elif y < x:
                right += y
                j += 1
            else:
                left = right = max(left, right) + x
                i += 1
                j += 1
        while i < len(nums1):
            left += nums1[i]
            i += 1
        while j < len(nums2):
            right += nums2[j]
            j += 1
        return max(left, right) % 1000000007
```

时间为 O(m+n)，辅助空间为 O(1)。

## 边界与验证

最后一个公共值之后两侧尾段也要比较。先比较完整分数，最后统一取模。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 双指针 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
