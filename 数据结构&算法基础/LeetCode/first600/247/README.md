# 247. 中心对称数 II

中等 · 算法 · [原题](https://leetcode.cn/problems/strobogrammatic-number-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../246/README.md) · [下一题](../248/README.md)

枚举所有指定长度的中心对称数，除单独零之外不允许前导零。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0200-0299/0247.Strobogrammatic%20Number%20II/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 从中心向两侧包裹合法数码对

奇数长度从三个可以自旋转的中心数码开始，偶数长度从空串开始。每轮给所有已有串包裹一对合法数码。

### 为什么成立

任一合法数去掉最外一对后仍满足旋转对称。按相反方向逐层扩展会生成所有可能，且外层与内部的拆分唯一。

时间复杂度为 `O(n·R)，R 为结果数量`，辅助空间为 `O(n·R)，包含中间层`。

### 边界条件

内部可以用零对，只有最后一轮必须排除前导零。一位数直接返回三个中心数码。

### Python 3

```python
class Solution:
    def findStrobogrammatic(self, n):
        parts = ["0", "1", "8"] if n % 2 else [""]
        for width in range(n % 2 + 2, n + 1, 2):
            pairs = (
                ("11", "69", "88", "96")
                if width == n
                else ("00", "11", "69", "88", "96")
            )
            parts = [p[0] + s + p[1] for s in parts for p in pairs]
        return parts
```

## C++ 与 Java 的实现细节

从两端向中间填入旋转数字对，最外层不能同时为零，单独的中心位只能为 0、1、8。若有 K 个答案，时间 O(nK)，除输出外空间 O(n)。

### C++

```cpp
class Solution {
public:
    vector<string> findStrobogrammatic(int n) {
        vector<string> out;
        string s(n, '0');
        auto dfs = [&](auto&& self, int i, int j) -> void {
            if (i > j) {
                out.push_back(s);
                return;
            }
            for (int k = 0; k < 5; k++) {
                char a = "01689"[k], b = "01986"[k];
                if ((i == 0 && n > 1 && a == '0') || (i == j && a != b)) continue;
                s[i] = a;
                s[j] = b;
                self(self, i + 1, j - 1);
            }
        };
        dfs(dfs, 0, n - 1);
        return out;
    }
};
```

### Java

```java
class Solution {
    private void dfs(char[] s, int i, int j, List<String> ans) {
        if (i > j) {
            ans.add(new String(s));
            return;
        }
        for (int k = 0; k < 5; k++) {
            char a = "01689".charAt(k), b = "01986".charAt(k);
            if ((i == 0 && s.length > 1 && a == '0') || (i == j && a != b)) continue;
            s[i] = a;
            s[j] = b;
            dfs(s, i + 1, j - 1, ans);
        }
    }
    public List<String> findStrobogrammatic(int n) {
        List<String> ans = new ArrayList<>();
        dfs(new char[n], 0, n - 1, ans);
        return ans;
    }
}
```

## 本地复核

Python 3 通过 4 项断言、C++ 通过 0 + 4 组、Java 通过 0 + 4 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
