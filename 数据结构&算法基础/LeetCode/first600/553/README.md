# 553. 最优除法

中等 · 算法 · [原题](https://leetcode.cn/problems/optimal-division/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../552/README.md) · [下一题](../554/README.md)

给按顺序相除的一组正整数加括号，使表达式的值最大。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/optimal-division/submissions/764054686/) | 93/93 | 0 ms | 100.00% | 19 MB | 79.17% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 只给首项之后的连除加括号

第一项保留在最外层，将第二项及其后的所有项按左结合相除，整体作为分母。

### 为什么成立

展开任意括号后，首项必在分子，第二项必在分母，其余每项只能以乘或除出现。题设各数均大于一，把第三项开始的所有数都放进分子就达到上界。

时间复杂度为 `O(n)`，辅助空间为 `O(n)`。

### 边界条件

一项或两项时没有需要改变的结合顺序，无须括号。

### Python 3

```python
class Solution:
    def optimalDivision(self, nums):
        pieces = list(map(str, nums))
        if len(pieces) <= 2:
            return "/".join(pieces)
        return pieces[0] + "/(" + "/".join(pieces[1:]) + ")"
```

## C++ 与 Java 的实现细节

首项始终属于分子，第二项始终属于分母。其余各项均大于一，让它们都成为乘在分子上的因子就能取最大值。只在三项以上给从第二项开始的连除加一对括号。按数值长度有界计时间 O(n)，输出空间 O(n)。

### C++

```cpp
class Solution {
public:
    string optimalDivision(vector<int>& nums) {
        string s = to_string(nums[0]);
        for (int i = 1; i < nums.size(); i++) {
            s += '/';
            if (i == 1 && nums.size() > 2) s += '(';
            s += to_string(nums[i]);
        }
        if (nums.size() > 2) s += ')';
        return s;
    }
};
```

### Java

```java
class Solution {
    public String optimalDivision(int[] nums) {
        StringBuilder s = new StringBuilder();
        s.append(nums[0]);
        for (int i = 1; i < nums.length; i++) {
            s.append('/');
            if (i == 1 && nums.length > 2) s.append('(');
            s.append(nums[i]);
        }
        if (nums.length > 2) s.append(')');
        return s.toString();
    }
}
```

## 本地复核

Python 3 通过 2 + 22 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
