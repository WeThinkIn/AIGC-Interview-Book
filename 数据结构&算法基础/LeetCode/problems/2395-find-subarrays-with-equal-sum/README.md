# 2395. 和相等的子数组

[力扣中国站原题](https://leetcode.cn/problems/find-subarrays-with-equal-sum/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

判断是否存在两个起点不同且元素和相等的长度为二的子数组。

## 按起点依次检查相邻元素和

每次求相邻两个数字的和，先查之前的集合，有重复就立即成功，否则加入集合。

## 为什么成立

每个长度为二的区间只会访问一次。当前和值已经出现就说明有另一个起点产生同样的和，扫描结束仍无重复则无解。

## Python 3 实现

```python
class Solution:
    def findSubarrays(self, nums):
        seen = set()
        for i in range(1, len(nums)):
            value = nums[i - 1] + nums[i]
            if value in seen:
                return True
            seen.add(value)
        return False
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

两个子数组允许重叠。数组只有两项时只有一个起点，不能形成一对。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
