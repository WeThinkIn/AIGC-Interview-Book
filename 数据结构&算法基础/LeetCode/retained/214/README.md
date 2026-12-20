# 214. 最短回文串

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/214/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 用 Z 函数找反串末尾与原串开头的最长匹配

把原串、分隔符和反串拼在一起。反串中某个位置的前缀匹配若正好延伸至末尾，这段匹配就是原串的回文前缀。按从左到右的顺序取最长者，将其余部分反向补到开头即可。匹配窗口只向右推进，时间和辅助空间 O(n)。

该 Python 3 版本已通过 2 组公开样例和 101 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
class Solution:
    def shortestPalindrome(self, s):
        size = len(s)
        if size < 2:
            return s
        text = s + "#" + s[::-1]
        n = len(text)
        z = [0] * n
        left = right = 0
        for i in range(1, n):
            if i < right:
                z[i] = min(right - i, z[i - left])
            while i + z[i] < n and text[z[i]] == text[i + z[i]]:
                z[i] += 1
            if i + z[i] > right:
                left, right = i, i + z[i]
            if i > size and i + z[i] == n:
                return s[z[i] :][::-1] + s
        return s
```
