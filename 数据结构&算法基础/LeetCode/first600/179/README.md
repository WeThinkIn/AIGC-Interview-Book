# 179. 最大数

中等 · 算法 · [原题](https://leetcode.cn/problems/largest-number/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../178/README.md) · [下一题](../180/README.md)

将给定的非负整数重排，拼接得到最大的十进制字符串。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/largest-number/submissions/764039218/) | 237/237 | 2 ms | 84.18% | 18.9 MB | 99.87% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 比较两种拼接顺序

对相邻两串 a 和 b，若 ab 大于 ba，就让 a 在前。按这条规则降序拼接。

### 为什么成立

把 a、b 对应的整数记为 A、B，位数记为 p、q。比较 ab 与 ba 等价于比较 A/(10ᵖ−1) 与 B/(10ᑫ−1)，所以次序可传递。交换相邻逆序对会让拼接结果变大，排序后便达到最大值。

时间复杂度为 `O(n log n · L)，L 为最长数字串长度`，辅助空间为 `O(nL)`。

### 边界条件

最大的一段为零说明所有项都为零，此时只输出一个零。

### Python 3

```python
from functools import cmp_to_key


class Solution:
    def largestNumber(self, nums):
        def order(a, b):
            ab, ba = a + b, b + a
            return (ab < ba) - (ab > ba)

        parts = sorted(map(str, nums), key=cmp_to_key(order))
        return "0" if parts[0] == "0" else "".join(parts)
```

## C++ 与 Java 的实现细节

比较两个字符串在两种拼接顺序下的大小，较大的拼接方式应排在前面。排序后若首项为零，整体只返回一个零。最大位数 L 时，时间 O(nL log n)，空间 O(nL)。

### C++

```cpp
class Solution {
public:
    string largestNumber(vector<int>& nums) {
        vector<string> a;
        for (int x : nums) a.push_back(to_string(x));
        sort(a.begin(), a.end(),
             [](const string& x, const string& y) { return x + y > y + x; });
        if (a.front() == "0") return "0";
        string out;
        for (auto& s : a) out += s;
        return out;
    }
};
```

### Java

```java
class Solution {
    public String largestNumber(int[] nums) {
        String[] a = new String[nums.length];
        for (int i = 0; i < nums.length; i++) a[i] = Integer.toString(nums[i]);
        Arrays.sort(a, (x, y) -> (y + x).compareTo(x + y));
        return a[0].equals("0") ? "0" : String.join("", a);
    }
}
```

## 本地复核

Python 3 通过 2 + 102 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
