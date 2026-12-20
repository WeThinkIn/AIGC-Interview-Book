# 2570. 合并两个二维数组 - 求和法

[力扣中国站原题](https://leetcode.cn/problems/merge-two-2d-arrays-by-summing-values/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

合并两组按编号递增的值，编号相同时相加，结果仍按编号排序。

## 归并时汇总相同编号

维护两边尚未处理的首行，先输出编号较小的一行。编号相同则输出一行和值并同时推进。

## 为什么成立

每次输出的是剩余最小编号。各数组内部编号唯一，因此当前输出后不会再遇到这个编号。

## Python 3 实现

```python
class Solution:
    def mergeArrays(self, nums1, nums2):
        ans = []
        i = j = 0
        while i < len(nums1) and j < len(nums2):
            a, x = nums1[i]
            b, y = nums2[j]
            if a == b:
                ans.append([a, x + y])
                i += 1
                j += 1
            elif a < b:
                ans.append(nums1[i])
                i += 1
            else:
                ans.append(nums2[j])
                j += 1
        while i < len(nums1):
            ans.append(nums1[i])
            i += 1
        while j < len(nums2):
            ans.append(nums2[j])
            j += 1
        return ans
```

时间为 O(m+n)，辅助空间为 O(1)，不计返回数组。

## 边界与验证

一边耗尽后按原序追加另一边的行。未合并的行与原输入共享引用。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 双指针

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
