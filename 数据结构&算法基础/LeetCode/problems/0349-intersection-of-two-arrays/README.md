# 349. 两个数组的交集

[力扣中国站原题](https://leetcode.cn/problems/intersection-of-two-arrays/) · 简单 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0301-0400.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/intersection-of-two-arrays/submissions/764146314/)已核对 57/57 个用例。运行时间 1 ms，击败 **37.36%**，内存 19.1 MB，击败 83.52%。 [查看同语言对比](../../官方判题.md)

求两个数组中都出现的不同整数，结果顺序任意。

## 在较小数组上建立集合

将较短数组转换为集合，再把较长数组作为可迭代对象交给集合求交，最后把结果转为列表。

## 为什么成立

交集中保留的值在两边都至少出现一次。集合只容纳一份相同的值，因此输出自然去重。

## Python 3 实现

```python
class Solution:
    def intersection(self, nums1, nums2):
        if len(nums1) > len(nums2):
            nums1, nums2 = nums2, nums1
        return list(set(nums1).intersection(nums2))
```

时间为 期望 O(m+n)，辅助空间为 O(min(m,n))。

## 对照实现 · 同时去重再取集合交集

将两个输入都转为集合，再用交集运算得到结果。

集合只保留出现过的值，交集同时要求两个集合中都存在，因此每个公共元素都只返回一次。

时间为 期望 O(m+n)，辅助空间为 O(m+n)。多为较长数组额外分配一个集合，换取先去重和批量求交集的便利。

```python
class Solution:
    def intersection(self, nums1, nums2):
        return list(set(nums1) & set(nums2))
```

## 边界与验证

直接传入另一边的列表即可，不必同时构造两个完整集合。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 哈希表 · 双指针 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
