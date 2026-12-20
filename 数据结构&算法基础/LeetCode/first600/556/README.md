# 556. 下一个更大元素 III

中等 · 算法 · [原题](https://leetcode.cn/problems/next-greater-element-iii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../555/README.md) · [下一题](../557/README.md)

用原数位组成严格更大的最小 32 位整数。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/next-greater-element-iii/submissions/764054802/) | 39/39 | 0 ms | 100.00% | 19 MB | 80.00% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 求十进制数位的下一排列

从右向左越过不增后缀，找到可以增大的最靠右位置。换入后缀中刚好比它大的数位，再反转后缀。

### 为什么成立

不增后缀已经是这些数位的最大排列。改变最右可变位，且只增到最小可选值，可保持前缀最小。交换后后缀仍不增，反转即可使它最小。

时间复杂度为 `O(d)，d 为位数`，辅助空间为 `O(d)`。

### 边界条件

没有上升相邻对时不存在下一个排列。构造成功后还需检查有符号整数上限。

### Python 3

```python
class Solution:
    def nextGreaterElement(self, n):
        s = list(str(n))
        i = len(s) - 2
        while i >= 0 and s[i] >= s[i + 1]:
            i -= 1
        if i < 0:
            return -1
        j = len(s) - 1
        while s[j] <= s[i]:
            j -= 1
        s[i], s[j] = s[j], s[i]
        s[i + 1 :] = s[i + 1 :][::-1]
        ans = int("".join(s))
        return ans if ans < 1 << 31 else -1
```

## C++ 与 Java 的实现细节

找到最长非递增后缀，交换它前面一位与后缀中最小的更大值，再把后缀反转为升序。先用 64 位读取新值，超出题面范围时返回负一。位数 d 下耗时和存储 O(d)。

### C++

```cpp
class Solution {
public:
    int nextGreaterElement(int n) {
        string s = to_string(n);
        if (!next_permutation(s.begin(), s.end())) return -1;
        long long ans = stoll(s);
        return ans > INT_MAX ? -1 : (int)ans;
    }
};
```

### Java

```java
class Solution {
    public int nextGreaterElement(int n) {
        char[] a = Integer.toString(n).toCharArray();
        int i = a.length - 2;
        while (i >= 0 && a[i] >= a[i + 1])
            i--;
        if (i < 0) return -1;
        int j = a.length - 1;
        while (a[j] <= a[i])
            j--;
        char tmp = a[i];
        a[i] = a[j];
        a[j] = tmp;
        for (int l = i + 1, r = a.length - 1; l < r; l++, r--) {
            tmp = a[l];
            a[l] = a[r];
            a[r] = tmp;
        }
        long x = Long.parseLong(new String(a));
        return x > Integer.MAX_VALUE ? -1 : (int) x;
    }
}
```

## 本地复核

Python 3 通过 2 + 22 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
