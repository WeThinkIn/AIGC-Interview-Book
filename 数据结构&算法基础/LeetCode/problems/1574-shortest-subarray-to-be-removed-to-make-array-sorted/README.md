# 1574. 删除最短的子数组使剩余数组有序

[力扣中国站原题](https://leetcode.cn/problems/shortest-subarray-to-be-removed-to-make-array-sorted/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

删除一段连续子数组，使其余部分按非递减顺序排列，求最短删除长度。

## 用单调移动的后缀起点接上有序前缀

先从右向左找最长有序后缀。依次扩大有序前缀，并把后缀起点移动到首个不小于当前前缀末值的位置，中间长度就是删除代价。

## 为什么成立

任何合法保留结果都由有序前缀和有序后缀组成。前缀末值非递减，所以最早能衔接的位置不会向左移动，两个指针都只需各扫描一次。

## Python 3 实现

```python
class Solution:
    def findLengthOfShortestSubarray(self, arr):
        n = len(arr)
        right = n - 1
        while right > 0 and arr[right - 1] <= arr[right]:
            right -= 1
        if right == 0:
            return 0
        ans = right
        left = 0
        while left == 0 or left < n and arr[left - 1] <= arr[left]:
            while right < n and arr[right] < arr[left]:
                right += 1
            ans = min(ans, right - left - 1)
            left += 1
        return ans
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

只保留后缀也是可选方案。后缀指针走到末尾时表示只保留前缀，原数组已排序时应直接返回零。

本地通过 3 组公开输入和 65 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 数组 · 双指针 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
