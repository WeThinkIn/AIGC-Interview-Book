# 961. 在长度 2N 的数组中找出重复 N 次的元素

[力扣中国站原题](https://leetcode.cn/problems/n-repeated-element-in-size-2n-array/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

在长度为 2n 的数组中，找出恰好出现 n 次的唯一重复元素。

## 只检查距离至多三的相同元素

先找相邻重复值，再检查相距二或三的位置。发现相同值即可返回。

## 为什么成立

若 n 个重复元素相邻出现位置的间隔都至少为四，则首尾跨度至少为 4(n−1)，对 n≥2 已大于可用跨度 2n−1，因此一定存在间隔至多三的两个副本。

## Python 3 实现

```python
class Solution:
    def repeatedNTimes(self, nums):
        for d in (1, 2, 3):
            for i in range(d, len(nums)):
                if nums[i] == nums[i - d]:
                    return nums[i]
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

n 为二时，两个副本可能恰好分处首尾，所以必须覆盖间隔三。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 抽屉原理

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
