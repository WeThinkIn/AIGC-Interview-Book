# 201. 数字范围按位与

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/201/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 直接截取两个端点的公共二进制前缀

异或结果的最高置位是两个端点第一次不同的位置。从这一位到最低位，区间中必有某个数在相应位置为零，因此按位与的结果只保留更高的公共部分。对固定字长整数，时间和辅助空间 O(1)。

该 Python 3 版本已通过 3 组公开样例和 100 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
class Solution:
    def rangeBitwiseAnd(self, left, right):
        bits = (left ^ right).bit_length()
        return (left >> bits) << bits
```
