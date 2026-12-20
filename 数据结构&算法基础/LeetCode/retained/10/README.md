# 10. 正则表达式匹配

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/10/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 只访问实际可达的匹配位置

用 (i,j) 表示尚未匹配的两个后缀。若下一位是星号，可跳过当前模式单元，或成功匹配一个字符后保留该单元继续。每次至少有一个下标前进，同一状态只计算一次。时间和缓存空间 O((m+1)(n+1))，调用深度 O(m+n)。

该 Python 3 版本已通过 3 组公开样例和 100 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
from functools import cache


class Solution:
    def isMatch(self, s: str, p: str) -> bool:
        @cache
        def match(i, j):
            if j == len(p):
                return i == len(s)
            first = i < len(s) and (p[j] == "." or p[j] == s[i])
            if j + 1 < len(p) and p[j + 1] == "*":
                return match(i, j + 2) or (first and match(i + 1, j))
            return first and match(i + 1, j + 1)

        return match(0, 0)
```
