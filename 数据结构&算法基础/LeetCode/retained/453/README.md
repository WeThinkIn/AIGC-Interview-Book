# 453. 最小操作次数使数组元素相等

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/453/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 单次遍历维护相对最小值的差之和

已读 i 个数时，累计值是它们与当前最小值的差之和。若新数比最小值小 d，之前 i 个数的差都要增加 d；否则只增加新数自身的差。每个数只读一次，可用于不能重复读取的输入流。时间 O(n)，辅助空间 O(1)。

该 Python 3 版本已通过 2 组公开样例和 65 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
class Solution:
    def minMoves(self, nums):
        base = nums[0]
        ans = 0
        for i, x in enumerate(nums):
            if x < base:
                ans += (base - x) * i
                base = x
            else:
                ans += x - base
        return ans
```
