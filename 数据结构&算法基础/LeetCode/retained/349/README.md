# 349. 两个数组的交集

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/349/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 差集的补集与提前结束

给较短的数组建集合。扫描另一数组时，遇到仍在集合中的值即输出并删除，因此每个值只返回一次。若集合提前变空，后续元素不再影响结果。期望时间 O(m+n)，辅助空间 O(min(m,n))。

该 Python 3 版本已通过 2 组公开样例和 75 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
class Solution:
    def intersection(self, nums1, nums2):
        if len(nums1) > len(nums2):
            nums1, nums2 = nums2, nums1
        left = set(nums1)
        out = []
        for x in nums2:
            if x in left:
                out.append(x)
                left.remove(x)
                if not left:
                    break
        return out
```
