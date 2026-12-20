# 423. 从英文中重建数字

[力扣中国站原题](https://leetcode.cn/problems/reconstruct-original-digits-from-english/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/reconstruct-original-digits-from-english/submissions/764048879/)已核对 24/24 个用例。运行时间 12 ms，击败 **73.81%**，内存 19.5 MB，击败 33.33%。 [查看同语言对比](../../官方判题.md)

将打乱顺序的英文数字单词还原为升序数字串。

## 先用唯一字母确定五种数字

先用 z、w、u、x、g 的次数确定零、二、四、六、八。再从其他字母的总频数中扣除已确定的贡献，得到剩余五种数字。

## 为什么成立

每个首轮字母只在一个数字的拼写中出现一次。移去已知贡献后，依次使用 o、h、f、s、i 可解出其余未知量，题设保证解存在。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def originalDigits(self, s):
        f = Counter(s)
        count = [0] * 10
        for d, c in ((0, "z"), (2, "w"), (4, "u"), (6, "x"), (8, "g")):
            count[d] = f[c]
        count[1] = f["o"] - count[0] - count[2] - count[4]
        count[3] = f["h"] - count[8]
        count[5] = f["f"] - count[4]
        count[7] = f["s"] - count[6]
        count[9] = f["i"] - count[5] - count[6] - count[8]
        return "".join(str(d) * v for d, v in enumerate(count))
```

时间为 O(n)，辅助空间为 O(n)，包括按数字分段生成的临时字符串。

## 边界与验证

计算 nine 的数量前先确定 five 的数量，因为这两个单词都包含 i。

本地通过 2 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

哈希表 · 数学 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
