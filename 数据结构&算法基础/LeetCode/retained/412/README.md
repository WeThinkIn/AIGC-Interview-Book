# 412. Fizz Buzz

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/412/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 用等步长切片覆盖倍数位置

先按位置生成数字文本，再把 3、5 和 15 的倍数依次写入。最后写 15 的倍数保证公共位置得到完整的 FizzBuzz。按题目给出的整数范围，生成过程耗时 O(n)，切片右侧的临时列表最多使用 O(n) 空间。

该 Python 3 版本已通过 3 组公开样例和 65 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
class Solution:
    def fizzBuzz(self, n):
        out = list(map(str, range(1, n + 1)))
        out[2::3] = ["Fizz"] * (n // 3)
        out[4::5] = ["Buzz"] * (n // 5)
        out[14::15] = ["FizzBuzz"] * (n // 15)
        return out
```
