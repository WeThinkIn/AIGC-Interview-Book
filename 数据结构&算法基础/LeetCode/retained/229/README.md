# 229. 多数元素 II

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/229/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 统计所有元素的实际频数

先记录每个值出现的次数，再筛出频数严格大于数组长度三分之一的键。无需第二次扫描原数据做候选核验。期望时间 O(n)，额外空间 O(d)，d 为不同取值个数。常数空间要求下使用两候选投票。

该 Python 3 版本已通过 3 组公开样例和 100 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
from collections import Counter


class Solution:
    def majorityElement(self, nums):
        bound = len(nums) // 3
        return [v for v, f in Counter(nums).items() if f > bound]
```
