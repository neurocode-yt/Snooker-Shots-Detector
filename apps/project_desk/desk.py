"""Project Desk for Windows. All machine-specific data lives in LocalAppData."""
import json
import os
import queue
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, Menu

import customtkinter as ui

DATA = Path(os.environ["LOCALAPPDATA"]) / "ProjectDesk" / "projects.json"
ROOT = Path(__file__).resolve().parents[2]
INK, MUTED, GREEN = "#183B36", "#617672", "#116B57"
BG, PALE = "#F4F6F2", "#DFEFE6"
KINDS = {"App": ("▶", PALE, GREEN), "Android": ("▯", "#EFE9FB", "#70519E"),
         "Folder": ("▤", "#FBEEDB", "#925917"), "GitHub": ("↗", "#E5EDFC", "#375D9D")}


def save(items):
    DATA.parent.mkdir(parents=True, exist_ok=True)
    tmp = DATA.with_suffix(".tmp")
    tmp.write_text(json.dumps(items, indent=2), encoding="utf8")
    tmp.replace(DATA)


def snooker():
    def ready():
        try:
            with socket.create_connection(("127.0.0.1", 8000), timeout=.4):
                return True
        except OSError:
            return False
    if not ready():
        os.startfile(str(ROOT / "start.bat"), cwd=str(ROOT))
        for _ in range(90):
            time.sleep(.5)
            if ready():
                break
        else:
            raise RuntimeError("Check the Snooker server window. Port 8000 is still unavailable.")
    webbrowser.open("http://127.0.0.1:8000/")


def launch(item):
    target = item["target"]
    if target == ":snooker":
        snooker()
    elif item["kind"] == "Android":
        errors = []
        for package in target.split():
            result = subprocess.run(
                ["adb", "shell", "monkey", "-p", package, "-c",
                 "android.intent.category.LAUNCHER", "1"], capture_output=True,
                text=True, creationflags=subprocess.CREATE_NO_WINDOW, timeout=15)
            if result.returncode == 0 and "Events injected: 1" in result.stdout:
                return
            errors.append(result.stderr or result.stdout)
        raise RuntimeError("Connect one authorized Android device with the app installed.\n"
                           + "\n".join(errors)[:350])
    elif item["kind"] == "GitHub":
        if not target.startswith("https://github.com/"):
            raise ValueError("Invalid GitHub address")
        webbrowser.open(target)
    else:
        path = Path(target)
        if not path.exists():
            raise FileNotFoundError("Target moved. Right-click the card to relink it.\n" + target)
        if path.suffix.lower() == ".py" and path.is_file():
            subprocess.Popen([sys.executable, str(path)], cwd=path.parent)
        else:
            os.startfile(str(path), cwd=str(path.parent))


def selected(items, group, query):
    return [i for i in items if (group == "All projects" or group == i["kind"]
            or group == "Favorites" and i.get("star"))
            and query.strip().casefold() in (i["name"]+" "+i.get("note", "")).casefold()]


def label(parent, text, size=14, color=INK, bold=False, **kwargs):
    return ui.CTkLabel(parent, text=text, text_color=color,
                       font=("Segoe UI", size, "bold" if bold else "normal"), **kwargs)


def button(parent, text, command, bg=GREEN, fg="white", **kwargs):
    return ui.CTkButton(parent, text=text, command=command, fg_color=bg, text_color=fg,
                        hover_color="#20594D" if fg == "white" else "#CDE6DC",
                        corner_radius=10, font=("Segoe UI", 14, "bold"), **kwargs)


class Desk(ui.CTk):
    def __init__(self):
        super().__init__()
        self.title("Project Desk")
        self.geometry("1120x740")
        self.iconbitmap(str(Path(__file__).with_name("desk.ico")))
        self.page = 0
        self.cards = {}
        self.minsize(850, 570)
        self.configure(fg_color=BG)
        self.items = json.loads(DATA.read_text(encoding="utf-8-sig")) if DATA.exists() else [
            dict(name="Snooker Video Editor", kind="App", target=":snooker", note="Local web editor")]
        self.results = queue.Queue()
        self.busy = set()
        self.group = "All projects"
        side = ui.CTkFrame(self, width=212, corner_radius=0, fg_color=INK)
        side.pack(side="left", fill="y")
        side.pack_propagate(False)
        label(side, "✦  Project Desk", 22, "#FFF4CA", True).pack(pady=(30, 35))
        label(side, "L I B R A R Y", 11, "#A1C5BC", True).pack(anchor="w", padx=26, pady=8)
        self.nav = {}
        for key, name in zip(["All projects", "Favorites", *KINDS],
                             ["▦    All projects", "★    Favorites", "▶    Desktop apps",
                              "▯    Android", "▤    Folders", "↗    GitHub"]):
            b = button(side, name, lambda k=key: self.change(k), anchor="w", height=43)
            b.pack(fill="x", padx=14, pady=3)
            self.nav[key] = b
        button(side, "＋   Add folder", self.add_folder, PALE, INK, height=40).pack(
            side="bottom", fill="x", padx=17, pady=(5, 24))
        button(side, "＋   Add app", self.add_file, height=40).pack(
            side="bottom", fill="x", padx=17, pady=5)
        top = ui.CTkFrame(self, fg_color="transparent")
        top.pack(fill="x", padx=30, pady=(28, 14))
        self.heading = label(top, "", 29, INK, True)
        self.heading.pack(side="left")
        self.search = ui.CTkEntry(top, placeholder_text="Search projects     Ctrl + F",
                                  width=265, height=42, corner_radius=13, fg_color="white",
                                  border_color="#DDE6DE", border_width=1)
        self.search.pack(side="right")
        self.search.bind("<KeyRelease>", lambda e: self.draw())
        self.bind("<Control-f>", lambda e: self.search.focus_set())
        self.bind("<Escape>", lambda e: self.change("All projects"))
        row = ui.CTkFrame(self, fg_color="transparent")
        row.pack(fill="x", padx=30)
        self.next = button(row, "Next  >", lambda: self.turn(1), PALE, INK, width=78)
        self.next.pack(side="right")
        self.prev = button(row, "<  Back", lambda: self.turn(-1), PALE, INK, width=78)
        self.prev.pack(side="right", padx=6)
        self.info = label(row, "", 13, MUTED)
        self.info.pack(side="left")
        self.grid_area = ui.CTkScrollableFrame(self, fg_color=BG)
        self.grid_area.pack(fill="both", expand=True, padx=(17, 9), pady=(0, 15))
        self.cols = 3
        self.bind("<Configure>", self.resize, add="+")
        self.change(self.group)
        self.after(150, self.poll)

    def resize(self, event):
        if event.widget is self:
            cols = max(2, min(5, int((event.width / self._get_window_scaling()-260)/270)))
            if cols != self.cols:
                self.cols = cols
                self.draw()

    def change(self, group):
        self.group = group
        if self.search.get():
            self.search.delete(0, "end")
        self.focus_set()
        for k, b in self.nav.items():
            b.configure(fg_color=GREEN if k == group else INK)
        self.heading.configure(text={"App": "Desktop apps", "Folder": "Folders"}.get(group, group))
        self.draw()

    def turn(self, delta):
        self.page += delta
        self.draw(reset=False)

    def draw(self, reset=True):
        if reset:
            self.page = 0
        area = self.grid_area
        for child in area.winfo_children():
            if isinstance(child, ui.CTkFrame):
                child.grid_remove()
            else:
                child.destroy()
        for n in range(5):
            area.columnconfigure(n, weight=int(n < self.cols), uniform="cards" if n < self.cols else "")
        matches = selected(self.items, self.group, self.search.get())
        size = self.cols * 3
        start = self.page * size
        total = len(matches)
        self.prev.configure(state="normal" if start else "disabled")
        self.next.configure(state="normal" if start + size < total else "disabled")
        self.info.configure(text=f"{min(start+1,total)}–{min(start+size,total)} of {total}   •   Right-click for options")
        matches = matches[start:start+size]
        if not matches:
            label(area, "Nothing here yet. Try another search or add a project.", 16, MUTED).grid(
                row=0, column=0, columnspan=self.cols, pady=70)
        for n, item in enumerate(matches):
            self.card(n, item)
        area._parent_canvas.yview_moveto(0)

    def card(self, n, item):
        if id(item) in self.cards:
            self.cards[id(item)].grid(row=n//self.cols, column=n%self.cols)
            return
        kind = item["kind"]
        icon, bg, fg = KINDS[kind]
        frame = ui.CTkFrame(self.grid_area, fg_color="white", corner_radius=18,
                            border_width=1, border_color="#E1E8E1")
        self.cards[id(item)] = frame
        frame.grid(row=n//self.cols, column=n%self.cols, padx=7, pady=7, sticky="nsew")
        line = ui.CTkFrame(frame, fg_color="transparent")
        line.pack(fill="x", padx=16, pady=(15, 4))
        label(line, "  "+icon+"   "+kind+"  ", 13, fg, True, fg_color=bg,
              corner_radius=9).pack(side="left")
        star = button(line, "★" if item.get("star") else "☆", lambda: self.toggle(item),
                      "white", "#AA6F0A" if item.get("star") else MUTED, width=32)
        star.configure(font=("Segoe UI Symbol", 21))
        star.pack(side="right")
        label(frame, item["name"], 17, INK, True, wraplength=224, justify="left",
              anchor="w", height=48).pack(fill="x", padx=17)
        label(frame, item.get("note", ""), 13, MUTED, anchor="w", wraplength=215,
              justify="left").pack(fill="x", padx=17)
        bar = ui.CTkFrame(frame, fg_color="transparent")
        bar.pack(side="bottom", fill="x", padx=15, pady=(12, 15))
        button(bar, "•••", lambda: self.menu(item), BG, INK, width=39, height=35).pack(side="right")
        action = {"App": "Launch", "Folder": "Open folder", "Android": "Open on phone",
                  "GitHub": "View on GitHub"}[kind]
        button(bar, action+"   ↗", lambda: self.run(item), width=100, height=35).pack(
            fill="x", expand=True, padx=(0, 7))
        for widget in [frame, *frame.winfo_children()]:
            widget.bind("<Button-3>", lambda e: self.menu(item))

    def menu(self, item):
        menu = Menu(self, tearoff=False, font=("Segoe UI", 11))
        if item.get("source"):
            menu.add_command(label="Open project folder", command=lambda: self.run(
                dict(kind="Folder", target=item["source"], name=item["name"])))
        menu.add_command(label="Show target", command=lambda: messagebox.showinfo(
            item["name"], item["target"] if item["target"] != ":snooker" else str(ROOT/"start.bat")))
        menu.add_command(label="Rename", command=lambda: self.rename(item))
        menu.add_command(label="Link to another app", command=lambda: self.add_file(item))
        menu.add_command(label="Remove from desk", command=lambda: self.remove(item))
        menu.tk_popup(self.winfo_pointerx(), self.winfo_pointery())

    def toggle(self, item):
        item["star"] = not item.get("star")
        self.persist()

    def clear_cards(self):
        for frame in self.cards.values():
            frame.destroy()
        self.cards.clear()

    def persist(self):
        self.clear_cards()
        save(self.items)
        self.draw()

    def rename(self, item):
        name = simpledialog.askstring("Rename", "Project name", initialvalue=item["name"], parent=self)
        if name and name.strip():
            item["name"] = name.strip()
            self.persist()

    def remove(self, item):
        if messagebox.askyesno("Remove from desk", "Remove this card? Your files will stay in place."):
            self.items.remove(item)
            self.persist()

    def add_folder(self):
        self.add(filedialog.askdirectory(), "Folder")

    def add_file(self, item=None):
        self.add(filedialog.askopenfilename(title="Choose an app, shortcut or file"), "App", item)

    def add(self, path, kind, item=None):
        if not path:
            return
        p = Path(path)
        if item is None:
            item = dict(name=p.name if kind == "Folder" else p.stem)
            self.items.insert(0, item)
        item.update(kind=kind, target=str(p), source=str(p if kind == "Folder" else p.parent),
                    note=p.parent.name)
        self.clear_cards()
        save(self.items)
        self.change("All projects")

    def run(self, item):
        key = item["target"]
        if key in self.busy:
            return
        item = item.copy()
        self.busy.add(key)
        self.info.configure(text="Opening "+item["name"]+"…")

        def worker():
            try:
                launch(item)
                self.results.put((item, None))
            except Exception as exc:
                self.results.put((item, str(exc)))
        threading.Thread(target=worker, daemon=True).start()

    def poll(self):
        while not self.results.empty():
            item, error = self.results.get()
            self.busy.discard(item["target"])
            self.info.configure(text=("Could not open " if error else "Requested launch of ")+item["name"])
            if error:
                messagebox.showerror(item["name"], error)
        self.after(150, self.poll)


if __name__ == "__main__":
    ui.set_appearance_mode("light")
    Desk().mainloop()
