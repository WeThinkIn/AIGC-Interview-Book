# 44. 通配符匹配

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/44/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 用位集并行推进通配符状态

将相邻星号合并，位 i 表示已经匹配模式前 i 个位置。普通字符和问号成功后左移一位，星号可以留在原位吸收当前字符，也可空转到下一位。合并星号后一次空转就够。若文本长 m、模式长 n，每个机器字容纳 w 位，固定字母表下时间 O((m+n)⌈(n+1)/w⌉)，辅助空间 O(⌈(n+1)/w⌉) 个字。

该 Python 3 版本已通过 3 组公开样例和 100 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
class Solution:
    def isMatch(self, s: str, p: str) -> bool:
        stars = wild = 0
        fixed = {}
        bit = 1
        previous = ""
        for ch in p:
            if ch == "*":
                if previous == "*":
                    continue
                stars |= bit
            elif ch == "?":
                wild |= bit
            else:
                fixed[ch] = fixed.get(ch, 0) | bit
            bit <<= 1
            previous = ch
        active = 1 | ((stars & 1) << 1)
        for ch in s:
            active = (active & stars) | ((active & (wild | fixed.get(ch, 0))) << 1)
            if not active:
                return False
            active |= (active & stars) << 1
        return bool(active & bit)
```
