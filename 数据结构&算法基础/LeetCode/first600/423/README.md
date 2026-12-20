# 423. 从英文中重建数字

中等 · 算法 · [原题](https://leetcode.cn/problems/reconstruct-original-digits-from-english/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../422/README.md) · [下一题](../424/README.md)

将打乱顺序的英文数字单词还原为升序数字串。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/reconstruct-original-digits-from-english/submissions/764048879/) | 24/24 | 12 ms | 73.81% | 19.5 MB | 33.33% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 先用唯一字母确定五种数字

先用 z、w、u、x、g 的次数确定零、二、四、六、八。再从其他字母的总频数中扣除已确定的贡献，得到剩余五种数字。

### 为什么成立

每个首轮字母只在一个数字的拼写中出现一次。移去已知贡献后，依次使用 o、h、f、s、i 可解出其余未知量，题设保证解存在。

时间复杂度为 `O(n)`，辅助空间为 `O(n)，包括按数字分段生成的临时字符串`。

### 边界条件

计算 nine 的数量前先确定 five 的数量，因为这两个单词都包含 i。

### Python 3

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

## C++ 与 Java 的实现细节

先看只出现在一种数字中的 z、w、u、x、g，确定五个偶数的个数。扣除已知字母的贡献后依次确定其他数字，按升序输出。时间 O(n)，除结果外空间 O(1)。

### C++

```cpp
class Solution {
public:
    string originalDigits(string s) {
        int f[128] = {}, d[10];
        for (char c : s)
            f[c]++;
        d[0] = f['z'];
        d[2] = f['w'];
        d[4] = f['u'];
        d[6] = f['x'];
        d[8] = f['g'];
        d[3] = f['h'] - d[8];
        d[5] = f['f'] - d[4];
        d[7] = f['s'] - d[6];
        d[1] = f['o'] - d[0] - d[2] - d[4];
        d[9] = f['i'] - d[5] - d[6] - d[8];
        string out;
        for (int i = 0; i < 10; i++)
            out.append(d[i], char('0' + i));
        return out;
    }
};
```

### Java

```java
class Solution {
    public String originalDigits(String s) {
        int[] f = new int[128], d = new int[10];
        for (int i = 0; i < s.length(); i++)
            f[s.charAt(i)]++;
        d[0] = f['z'];
        d[2] = f['w'];
        d[4] = f['u'];
        d[6] = f['x'];
        d[8] = f['g'];
        d[3] = f['h'] - d[8];
        d[5] = f['f'] - d[4];
        d[7] = f['s'] - d[6];
        d[1] = f['o'] - d[0] - d[2] - d[4];
        d[9] = f['i'] - d[5] - d[6] - d[8];
        StringBuilder out = new StringBuilder();
        for (int i = 0; i < 10; i++)
            for (int j = 0; j < d[i]; j++)
                out.append((char) ('0' + i));
        return out.toString();
    }
}
```

## 本地复核

Python 3 通过 2 + 65 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
