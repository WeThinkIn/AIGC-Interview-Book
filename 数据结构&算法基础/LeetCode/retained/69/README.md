# 69. x 的平方根

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/69/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 逐个确定平方根的二进制位

从可能出现的最高位开始试置 1。候选的平方不超过 x 时保留该位；若超过，更低位全部置零也无法修正，因此必须舍弃。对题目的定长整数做 O(log(x+1)) 次检查，辅助空间 O(1)。

该 Python 3 版本已通过 2 组公开样例和 111 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
class Solution:
    def mySqrt(self, x: int) -> int:
        answer = 0
        for i in range((x.bit_length() - 1) // 2, -1, -1):
            trial = answer | (1 << i)
            if trial * trial <= x:
                answer = trial
        return answer
```
