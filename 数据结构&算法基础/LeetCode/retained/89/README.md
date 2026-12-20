# 89. 格雷编码

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/89/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 从末尾向前反射已经生成的序列

每轮把旧序列逆序补到末尾，新半段统一加上当前最高位。拼接处只改变最高位，整轮首尾也只差最高位，其他相邻关系沿用上一轮。时间 O(2^n)，不计结果只需要 O(1) 辅助空间。

该 Python 3 版本已通过 2 组公开样例和 16 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
class Solution:
    def grayCode(self, n: int) -> list[int]:
        out = [0]
        for bit in range(n):
            high = 1 << bit
            for i in range(high - 1, -1, -1):
                out.append(out[i] | high)
        return out
```
