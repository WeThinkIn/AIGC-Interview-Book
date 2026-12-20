# 179. 最大数

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/179/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 将循环小数对应的数字序列作为排序键

拼接 ab 大于 ba 等价于 a/(10^len(a)−1) 大于 b/(10^len(b)−1)。这两个分数的小数展开分别重复 a、b。若二者不同，前 len(a)+len(b) 位内必出现差异，因此把每个字符串重复到两倍最大位数即可进行精确排序，无需浮点数。n 个数的最大位数为 L，时间 O(nL log n)，辅助空间 O(nL)。

该 Python 3 版本已通过 2 组公开样例和 102 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
class Solution:
    def largestNumber(self, nums):
        parts = list(map(str, nums))
        width = 2 * max(map(len, parts))
        parts.sort(
            key=lambda s: (s * ((width + len(s) - 1) // len(s)))[:width], reverse=True
        )
        return "0" if parts[0] == "0" else "".join(parts)
```
