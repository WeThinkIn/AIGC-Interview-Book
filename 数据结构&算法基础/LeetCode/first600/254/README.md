# 254. 因子的组合

中等 · 算法 · [原题](https://leetcode.cn/problems/factor-combinations/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../253/README.md) · [下一题](../255/README.md)

列出整数 n 的所有非平凡因子组合，不区分因子的排列次序。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0200-0299/0254.Factor%20Combinations/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 按非递减因子递归拆分余数

从上一个已选因子起试除余数。找到因子时先记录由这个因子和商收尾的组合，再尝试继续拆分商。

### 为什么成立

任意合法组合都可按非递减顺序唯一排列。至少还有两个因子时，最小因子不超过当前余数的平方根，枚举不会遗漏。

时间复杂度为 `O(∑√x+L)，遍历各递归状态的余数 x，L 为结果总长度`，辅助空间为 `O(log n)，不计结果`。

### 边界条件

不允许因子一和只含原数的组合。质数没有答案。

### Python 3

```python
from math import isqrt


class Solution:
    def getFactors(self, n):
        ans = []
        path = []

        def split(x, start):
            for f in range(start, isqrt(x) + 1):
                if x % f:
                    continue
                path.append(f)
                ans.append(path + [x // f])
                split(x // f, f)
                path.pop()

        split(n, 2)
        return ans
```

## C++ 与 Java 的实现细节

从上一因子开始枚举到剩余值的平方根，保证因子非递减。找到整除项时先记录一组，再把余下商继续拆分。若访问 R 个递归状态，时间上界 O(R√n+输出总长)，递归和路径占 O(log n)。

### C++

```cpp
class Solution {
public:
    vector<vector<int>> getFactors(int n) {
        vector<vector<int>> out;
        vector<int> path;
        auto dfs = [&](auto&& self, int v, int start) -> void {
            for (int d = start; d <= v / d; d++)
                if (v % d == 0) {
                    path.push_back(d);
                    path.push_back(v / d);
                    out.push_back(path);
                    path.pop_back();
                    self(self, v / d, d);
                    path.pop_back();
                }
        };
        dfs(dfs, n, 2);
        return out;
    }
};
```

### Java

```java
class Solution {
    private void dfs(int v, int start, List<Integer> path, List<List<Integer>> out) {
        for (int d = start; d <= v / d; d++)
            if (v % d == 0) {
                path.add(d);
                path.add(v / d);
                out.add(new ArrayList<>(path));
                path.remove(path.size() - 1);
                dfs(v / d, d, path, out);
                path.remove(path.size() - 1);
            }
    }
    public List<List<Integer>> getFactors(int n) {
        List<List<Integer>> out = new ArrayList<>();
        dfs(n, 2, new ArrayList<>(), out);
        return out;
    }
}
```

## 本地复核

Python 3 通过 129 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
