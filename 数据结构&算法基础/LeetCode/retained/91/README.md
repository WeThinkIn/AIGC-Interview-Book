# 91. 解码方法

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/91/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 从右向左统计可解码的后缀

保留从下一位出发及从下两位出发的解码数。当前位为零不能单独成码；当前两位能构成 10 到 26 时才加入第二种选择。扫描结束时保留的第一项就是整串答案。时间 O(n)，不计整数本身的位数，辅助空间 O(1)。

该 Python 3 版本已通过 3 组公开样例和 110 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
class Solution:
    def numDecodings(self, s: str) -> int:
        a, b = 1, 0
        nxt = "9"
        for ch in reversed(s):
            if ch == "0":
                a, b = 0, a
            elif ch == "1" or (ch == "2" and nxt < "7"):
                a, b = a + b, a
            else:
                b = a
            nxt = ch
        return a
```
