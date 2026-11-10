from contextvars import ContextVar
from contextlib import contextmanager
from pathlib import Path
import yaml
from typing import cast
import re
from dataclasses import dataclass, field

SKILL_FRONTMATTER = re.compile(
    r"^---\s*\r?\n(.*?)\r?\n---\s*\r?\n?",
    re.DOTALL,
)
@dataclass
class _SkillSnapshot():
    enrties:list[dict[str,str]|None]=None
    metadaate:dict[str,dict[str,object]|None]=field(default_factory=dict)

class SkillLoader:
    def __init__(self, workspace:Path,builtin_skills_dir:Path):
        self._snapshot: ContextVar[_SkillSnapshot|None]=ContextVar("skill_snapshot",default=None)
        self.workspace=workspace
        self.workspace_skills=self.workspace/"skills"
        self.builtin_skills=builtin_skills_dir
    #让skill的内容在当前这一次任务中进行缓存，不是永久保存
    @contextmanager
    def snapshot(self):
        #当前有缓存
        if self._snapshot.get() is not None:
            #那直接复用缓存，开始执行with中的代码
            yield
            #执行完后with之后的内容退出
            return
        #没有缓存则创建缓存
        else:
            token=self._snapshot.set(_SkillSnapshot())
            try:
                yield
            finally:
                self._snapshot.reset(token)

    def list_skills(self):
        with self._snapshot:
            self._list_skills()

    def _list_skills(self):
        #判断snapshot里有没有内容，即是否已经扫描过skills了
        snapshot=self._snapshot.get()
        if snapshot is not None and snapshot.enrties is not None:
            skills=snapshot.enrties
        else:
            #进行扫描
            skills=self._discvoer_skills()
            if snapshot is not None:
                snapshot.enrties=skills
        return skills

    def _discvoer_skills(self):
        """
        当前版本只考虑两种skills,一种是内置skills，即开发agent时添加的skills(built-in)，一种是用户安装的skills(workspace)
        """
        #扫描工作区skills
        skills=self._skill_entries_form_dir(self.workspace_skills,"workspace")
        #记录已有的 Skill 名称，避免内置 Skill 重名,以工作区skill为主
        seen_names=[skill.name for skill in skills]
        #扫描内置skills
        if self.builtin_skills and self.builtin_skills.exists():
            skills.extend(self._skill_entries_form_dir(self.builtin_skills,"builtin",skip_names=seen_names))
        return skills
    def _skill_entries_form_dir(self,base:Path,source:str,*,skip_names:list=None) -> list[dict[str,str]]:
        """
        从目录中读取所有的skill
        """
        entries:list[dict[str,str]]=[]
        if not base.exists():
            return []
        for skill_dir in base.iterdir():
            #如果不是目录
            if not skill_dir.is_dir():
                continue
            skill_file=skill_dir/"SKILL.md"
            if not skill_file.exists():
                continue
            name=skill_dir.name
            if skip_names is not None and name in skip_names:
                continue
            entries.append({"name":name,"path":str(skill_file),"source":source})
        return entries

    def build_skill_summary(self):
        with self._snapshot:
            self._build_skill_summary()
    def _build_skill_summary(self):
        """
            返回所有skills的summary
        """
        all_skills=self.list_skills()
        if all_skills is None:
            return ""
        sections:list[str]=[] #同类skill
        groups = (
            ("Workspace skills", "workspace", self.workspace_skills),
            ("Built-in skills", "builtin", self.builtin_skills),
        )
        for label,source,root in groups:
            entries=[skill for skill in all_skills if skill.source==source]
            if not entries:
                continue
            #转成绝对路径,先都用绝对路径
            resolved_root = root.expanduser().resolve()
            lines=[f"### {label}(`({resolved_root})`)"]
            for entry in entries:
                name=entry["name"]
                desc=self.get_skill_description(name)
                path=Path(entry["path"]).expanduser().resolve()
                lines.append(f"- **{name}** — {desc}  `{path}`")
            #同一类的skill加换行连接
            sections.append("\n".join(lines))
        return "\n\n".join(sections)
    def get_skill_description(self,name:str):
        meta=self.get_skill_metadate(name)
        if meta is not None:
            description=meta.get_skill_metadate["description"] if meta else None
        if isinstance(description, str) and description:
            return description
        return name  # Fallback to skill name
    def get_skill_metadate(self,name:str):
        """
        从skill frontmatter获取元数据
        """
        snapshot=self._snapshot.get()
        if snapshot is not None and snapshot.metadata is not None:
            return snapshot.metadata[name]
        meta= self.parse_skill_metadata(self.load_skill(name) or "")
        if snapshot is not None:
            snapshot.metadata[name] = meta
        return meta

    def parse_skill_metadata(content: str) -> dict[str, object] | None:
        """
        从SKILL.md中提取frontmatter为python字典
        """
        if not (match := SKILL_FRONTMATTER.match(content)):
            return None
        try:
            parsed = yaml.safe_load(match.group(1))
        except yaml.YAMLError:
            return None
        if not isinstance(parsed, dict):
            return None
        return {str(key): value for key, value in cast(dict[object, object], parsed).items()}

    def load_skill(self,name:str):
        with self._snapshot:
            self._load_skill(name)

    def _load_skill(self, name: str) -> str | None:
        """
        根据 Skill 名称加载完整 SKILL.md 内容
        """
        # 1. 获取所有已经发现的 Skills
        skills = self.list_skills()
        # 2. 根据名称查找对应的 Skill
        entry = next(
            (
                skill
                for skill in skills
                if skill["name"] == name
            ),
            None,
        )
        # 3. 如果不存在，返回 None
        if entry is None:
            return None
        # 4. 读取 SKILL.md
        skill_path = Path(entry["path"])
        content = skill_path.read_text(encoding="utf-8")
        # 5. 返回完整内容
        return content
