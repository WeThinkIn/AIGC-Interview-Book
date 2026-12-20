# 2248. 多个数组求交集

[力扣中国站原题](https://leetcode.cn/problems/intersection-of-multiple-arrays/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

找出出现在每一个数组中的元素，并按递增顺序返回。

## 逐行缩小公共元素集合

将第一行转成集合，依次与其余行求交集，若中途为空则提前结束，最后对剩余数字排序。

## 为什么成立

处理前 i 行后，集合里恰好是这些行共有的值。和下一行求交会精确去除其中缺席的值，遍历完即得全局交集。

## Python 3 实现

```python
class Solution:
    def intersection(self, nums):
        common = set(nums[0])
        for row in nums:
            common.intersection_update(row)
            if not common:
                break
        return sorted(common)
```

时间为 O(L + d log(d+1))，L 为元素总数，d 为交集大小，辅助空间为 O(s)，s 为首行长度。

## 边界与验证

一旦交集为空，更多行不可能把值加回来。只有一行时仍要升序返回。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 计数 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
