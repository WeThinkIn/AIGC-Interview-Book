# 306. 累加数

中等 · 算法 · [原题](https://leetcode.cn/problems/additive-number/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../305/README.md) · [下一题](../307/README.md)

判断数字串能否分成至少三项，每项从第三项起都等于前两项之和。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/additive-number/submissions/764044008/) | 50/50 | 0 ms | 100.00% | 18.9 MB | 100.00% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 确定前两项后逐项验证

枚举前两个数字的结束位置。之后每个数字的内容和长度都由前两项决定，依次与原串匹配。

### 为什么成立

任意合法分割都对应某一对初始边界。选定后其余位置没有选择余地，若逐项匹配正好耗尽字符串，就构成一个合法序列。

时间复杂度为 `O(n³)，按题设至多 35 位计`，辅助空间为 `O(n)`。

### 边界条件

多位数不能以零开头。剩余位数少于前两项的较大位数时不可能容纳下一项。Python 整数能容纳题设长度。

### Python 3

```python
class Solution:
    def isAdditiveNumber(self, num):
        n = len(num)
        for i in range(1, (n - 1) // 2 + 1):
            if i > 1 and num[0] == "0":
                break
            for j in range(i + 1, n):
                if (num[i] == "0" and j > i + 1) or n - j < max(i, j - i):
                    break
                a, b = int(num[:i]), int(num[i:j])
                pos = j
                while pos < n:
                    c = a + b
                    text = str(c)
                    if not num.startswith(text, pos):
                        break
                    a, b = b, c
                    pos += len(text)
                if pos == n:
                    return True
        return False
```

## C++ 与 Java 的实现细节

枚举前两个数的分界，剩余项由相邻两项唯一决定。逐位相加生成下一段，避免把长数字装进定长整数。多位数不得以零开头。最坏耗时 O(n³)，辅助空间 O(n)。

### C++

```cpp
class Solution {
public:
    bool isAdditiveNumber(string num) {
        int n = num.size();
        auto add = [](const string& a, const string& b) {
            string t;
            int carry = 0, i = a.size(), j = b.size();
            while (i || j || carry) {
                if (i) carry += a[--i] - '0';
                if (j) carry += b[--j] - '0';
                t += char('0' + carry % 10);
                carry /= 10;
            }
            reverse(t.begin(), t.end());
            return t;
        };
        for (int i = 1; i <= n / 2; i++) {
            if (i > 1 && num[0] == '0') break;
            for (int j = i + 1; j + max(i, j - i) <= n; j++) {
                if (j > i + 1 && num[i] == '0') break;
                string a = num.substr(0, i), b = num.substr(i, j - i);
                int k = j;
                while (k < n) {
                    string c = add(a, b);
                    if (num.compare(k, c.size(), c)) break;
                    k += c.size();
                    a = move(b);
                    b = move(c);
                }
                if (k == n) return true;
            }
        }
        return false;
    }
};
```

### Java

```java
class Solution {
    private String add(String a, String b) {
        StringBuilder t = new StringBuilder();
        int carry = 0, i = a.length(), j = b.length();
        while (i > 0 || j > 0 || carry > 0) {
            if (i > 0) carry += a.charAt(--i) - '0';
            if (j > 0) carry += b.charAt(--j) - '0';
            t.append((char) ('0' + carry % 10));
            carry /= 10;
        }
        return t.reverse().toString();
    }
    public boolean isAdditiveNumber(String num) {
        int n = num.length();
        for (int i = 1; i <= n / 2; i++) {
            if (i > 1 && num.charAt(0) == '0') break;
            for (int j = i + 1; j + Math.max(i, j - i) <= n; j++) {
                if (j > i + 1 && num.charAt(i) == '0') break;
                String a = num.substring(0, i), b = num.substring(i, j);
                int k = j;
                while (k < n) {
                    String c = add(a, b);
                    if (!num.startsWith(c, k)) break;
                    k += c.length();
                    a = b;
                    b = c;
                }
                if (k == n) return true;
            }
        }
        return false;
    }
}
```

## 本地复核

Python 3 通过 2 + 83 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
