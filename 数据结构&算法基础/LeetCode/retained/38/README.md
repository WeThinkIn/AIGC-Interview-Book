# 38. 外观数列

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/38/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 用字节序列记录连续段

从数字 1 开始，上一项每段最多含三个相同字符。编码后每段只贡献一个计数和一个数字，若出现四个相同字符，必然包含相邻两段相同的原数字，与分段定义矛盾。用十进制字符的字节值直接写出计数，不必反复构造小字符串。时间与各项总长度成正比，额外空间为相邻两项的长度之和。

该 Python 3 版本已通过 2 组公开样例和 30 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
class Solution:
    def countAndSay(self, n: int) -> str:
        data = b"1"
        for _ in range(n - 1):
            out = bytearray()
            emit = out.append
            last = data[0]
            count = 48
            for b in data:
                if b == last:
                    count += 1
                else:
                    emit(count)
                    emit(last)
                    count = 49
                    last = b
            emit(count)
            emit(last)
            data = out
        return data.decode("ascii")
```
