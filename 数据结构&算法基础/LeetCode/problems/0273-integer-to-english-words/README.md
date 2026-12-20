# 273. 整数转换英文表示

[力扣中国站原题](https://leetcode.cn/problems/integer-to-english-words/) · 困难 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0201-0300.md)

本次实测优先选用[对照实现](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/integer-to-english-words/submissions/764145654/)已核对 601/601 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.3 MB，击败 59.77%。 [查看同语言对比](../../官方判题.md)

把非负整数转换为标准英文单词表示。

## 按千分组分别读出百位和十位

依次取出十亿、百万、千和个位组。每个非零组先读百位，剩余部分若达到二十就拆成整十与个位，否则直接查表。

## 为什么成立

千进制分组唯一决定每个量级的系数。每组至多三位，按位输出非零部分并附上相应量级，拼接就得到完整读法。

## Python 3 实现

```python
class Solution:
    def numberToWords(self, num):
        if num == 0:
            return "Zero"
        small = "Zero One Two Three Four Five Six Seven Eight Nine Ten Eleven Twelve Thirteen Fourteen Fifteen Sixteen Seventeen Eighteen Nineteen".split()
        tens = [
            "",
            "",
        ] + "Twenty Thirty Forty Fifty Sixty Seventy Eighty Ninety".split()
        ans = []
        for div, label in (
            (10**9, "Billion"),
            (10**6, "Million"),
            (1000, "Thousand"),
            (1, ""),
        ):
            group, num = divmod(num, div)
            if group == 0:
                continue
            hundreds, rem = divmod(group, 100)
            if hundreds:
                ans.extend((small[hundreds], "Hundred"))
            if rem >= 20:
                ans.append(tens[rem // 10])
                rem %= 10
            if rem:
                ans.append(small[rem])
            if label:
                ans.append(label)
        return " ".join(ans)
```

时间为 O(log(num+1)+1)，辅助空间为 O(1)，题设最多四个三位组。

## 对照实现 · 由最高有效数量级递归拼写

查表处理二十以下的整数和整十数。遇到更大的数，把最高单位的系数与余数分别转成英文，中间补上数量单位。

最高有效单位与系数唯一，余数比该单位小。每次处理的整数都严格减小，且按从大到小的顺序保留非零分组。

时间为 给定 32 位值域下 O(1)，辅助空间为 O(1)。只有输入为零时才输出 Zero。余数为零时不能追加空格或 Zero。

```python
class Solution:
    def numberToWords(self, num):
        small = (
            "Zero",
            "One",
            "Two",
            "Three",
            "Four",
            "Five",
            "Six",
            "Seven",
            "Eight",
            "Nine",
            "Ten",
            "Eleven",
            "Twelve",
            "Thirteen",
            "Fourteen",
            "Fifteen",
            "Sixteen",
            "Seventeen",
            "Eighteen",
            "Nineteen",
        )
        tens = (
            "",
            "",
            "Twenty",
            "Thirty",
            "Forty",
            "Fifty",
            "Sixty",
            "Seventy",
            "Eighty",
            "Ninety",
        )

        def spell(x):
            if x < 20:
                return small[x]
            if x < 100:
                d, r = divmod(x, 10)
                return tens[d] + (" " + small[r] if r else "")
            if x < 1000:
                base, tag = 100, " Hundred"
            elif x < 10**6:
                base, tag = 1000, " Thousand"
            elif x < 10**9:
                base, tag = 10**6, " Million"
            else:
                base, tag = 10**9, " Billion"
            q, r = divmod(x, base)
            return spell(q) + tag + (" " + spell(r) if r else "")

        return spell(num)
```

## 边界与验证

整数零单独写作 Zero，其他数跳过全零的组。用空格连接单词，避免多余空格。

本地通过 3 组公开输入和 109 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

递归 · 数学 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
